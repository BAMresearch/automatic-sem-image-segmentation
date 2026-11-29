from __future__ import annotations

import os
import time
from typing import Any, Callable, Sequence
from PIL import Image
from scipy import ndimage
import numpy as np
import keras
from tqdm import tqdm

import HelperFunctions
from UNet_Segmentation import ReflectionPadding2D, configure_gpus  # Shared with the UNet

Tensor = Any  # Backend tensor (tf.Tensor/torch.Tensor) or symbolic keras tensor

if os.environ["KERAS_BACKEND"] == "torch":
    import torch
elif os.environ["KERAS_BACKEND"] == "tensorflow":
    import tensorflow as tf
else:
    raise NotImplementedError('Unsupported backend. Please make sure the environment variable "KERAS_BACKEND" is set either to "tensorflow" or to "torch".')


class CycleGAN:
    def __init__(self, root_dir: str = './', image_shape: tuple[int, int, int] = (384, 384, 1), allow_memory_growth: bool = True, use_gpus_no: Sequence[int] = (0, ), particle_type: str | None = None) -> None:
        # Training and hyperparameters
        self.batch_size = 2
        self.epochs = 50
        self.learning_rate = 2e-4
        self.use_data_loader = False
        self.filters = 32
        self.num_downsampling_blocks_gen = 3
        self.num_residual_blocks_gen = 9
        self.num_upsampling_blocks_gen = 3
        self.num_downsampling_blocks_disc = 2

        # GPU configuration
        self.allow_memory_growth = allow_memory_growth
        self.use_gpus_no = use_gpus_no
        configure_gpus(allow_memory_growth, use_gpus_no)

        # Losses and Loss Weights; cycle and identity loss for A->B (images->binary masks) can be set to BinaryCrossentropy instead of MeanAbsoluteError, but this makes the network asymmetric (last layer in Generator_A (i.e., the generator that generates B from A or Masks from Images) will be sigmoid instead of tanh), and it might be necessary to adjust lambda_cycle_A (and lambda_identity_A if used)
        self.lambda_cycle_a = 10
        self.lambda_cycle_b = 10
        self.use_binary_crossentropy = False

        # Linear decay of learning rate, for both discriminators and generators
        self.use_linear_decay = True
        self.decay_epoch = int(0.75 * self.epochs)  # The epoch where the linear decay of the learning rates start

        # Identity loss - send images from B to G_A2B (and the opposite) to teach identity mappings; set to value > 0 (e.g., 0.5) to enable identity mapping - not compatible with use_binary_crossentropy
        self.lambda_identity_a = 0.5
        self.lambda_identity_b = 0.5

        # Generator gradients - if False, each generator is only updated with the gradients of its "own" loss terms (adversarial loss of its output, the cycle in which it is the *second* generator, and its identity loss).
        # This prevents the image->mask generator from being optimized to hide image information (e.g. texture) in the masks, which helps against shifted masks and hallucinated particles.
        # If True, both generators are updated with the gradient of the sum of all losses (as in the original CycleGAN paper).
        # NB: Before v1.3.1, the tensorflow backend behaved like False and the pytorch backend behaved like True.
        self.full_cycle_gradients = False

        # Noise in the cycle - standard deviation of Gaussian noise added to the generated (fake) masks before they are translated back to images during training (only used in the A->B->A cycle).
        # Set to a small value (e.g., 0.05 - 0.1) to prevent the generators from "hiding" information in the masks (steganography), which can cause shifted masks and hallucinated particles (see Bashkirova et al., NeurIPS 2019).
        self.cycle_noise_std = 0.0

        # Skip Connection - adds a skip connection between the input and output in the generator (conceptually similar to an identity mapping)
        self.use_skip_connection = True

        # Resize convolution - instead of transpose convolution in deconvolution layers - can reduce checkerboard artifacts but the blurring might affect the cycle-consistency
        self.use_resize_convolution = False

        # Discriminator regularization - avoid "overtraining" the discriminator
        self.label_smoothing_factor = 0.0  # Label smoothing factor - set to a small value (e.g., 0.1) to avoid overconfident discriminator guesses and very low discriminator losses (too strong discriminators can be problematic for generators due to adversarial nature of GANs)
        self.gaussian_noise_value = 0.15   # Set to a small value (e.g., 0.15) to add Gaussian Noise to the discriminator layers (can help against mode collapse and "overtraining" the discriminator)

        # Invert images
        self.invert_images = False  # Set to true to invert images (can help if masks are white on black background, but particles are black on light background (e.g. in TEM or TSEM images)

        # Image pool size for discriminator
        self.image_pool_size = 50

        # Set up directories and variables
        self.gen_a = None
        self.gen_b = None
        self.disc_a = None
        self.disc_b = None
        self.adv_loss_fn = None
        self.model = None
        self.data = None
        self.kernel_init = None
        self.gamma_init = None
        self.root_dir = root_dir
        self.particle_type = particle_type
        self.work_dir = HelperFunctions.cycle_gan_dir(root_dir, particle_type)  # For a particle type, the working directory is a subfolder of 2_CycleGAN
        self.model_dir = os.path.join(self.work_dir, 'Models')
        self.image_shape = image_shape
        self.prefix = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
        self.cycle_loss_fn_a = keras.losses.MeanAbsoluteError()
        self.cycle_loss_fn_b = keras.losses.MeanAbsoluteError()
        self.identity_loss_fn_a = keras.losses.MeanAbsoluteError()
        self.identity_loss_fn_b = keras.losses.MeanAbsoluteError()
        self.image_pool_a = None  # Created in start_training (so that changes to image_pool_size after construction are respected, and no pool memory is allocated for inference)
        self.image_pool_b = None

        # Arrays for training and test data
        self.train_a = HelperFunctions.get_image_file_paths_from_directory(os.path.join(self.work_dir, 'data', 'trainA'))
        self.test_a = HelperFunctions.get_image_file_paths_from_directory(os.path.join(self.work_dir, 'data', 'testA'))
        self.train_b = HelperFunctions.get_image_file_paths_from_directory(os.path.join(self.work_dir, 'data', 'trainB'))
        self.test_b = HelperFunctions.get_image_file_paths_from_directory(os.path.join(self.work_dir, 'data', 'testB'))

    def create_model(self) -> CycleGanModel:
        assert not (self.use_binary_crossentropy and (self.lambda_identity_a > 0 or self.lambda_identity_b > 0)), 'In the current implementation, binary crossentropy cannot be used with identity mapping. Please set either self.use_binary_crossentropy = False or both identity losses to 0.'

        if self.use_binary_crossentropy:
            self.cycle_loss_fn_a = keras.losses.BinaryCrossentropy()
            self.cycle_loss_fn_b = keras.losses.MeanAbsoluteError()
            self.identity_loss_fn_a = keras.losses.BinaryCrossentropy()
            self.identity_loss_fn_b = keras.losses.MeanAbsoluteError()

        # Weights initializer for the layers.
        # keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.kernel_init = keras.initializers.GlorotUniform(keras.random.SeedGenerator(0))
        # Gamma initializer for instance normalization.
        # self.gamma_init = keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self.gamma_init = 'ones'
        # Loss function for evaluating adversarial loss
        self.adv_loss_fn = keras.losses.MeanSquaredError()

        # Build the generators and discriminators
        self.gen_a = self.get_resnet_generator(name="generator_A",
                                               filters=self.filters,
                                               num_downsampling_blocks=self.num_downsampling_blocks_gen,
                                               num_residual_blocks=self.num_residual_blocks_gen,
                                               num_upsample_blocks=self.num_upsampling_blocks_gen,
                                               use_binary_crossentropy=self.use_binary_crossentropy,
                                               )
        self.gen_b = self.get_resnet_generator(name="generator_B",
                                               filters=self.filters,
                                               num_downsampling_blocks=self.num_downsampling_blocks_gen,
                                               num_residual_blocks=self.num_residual_blocks_gen,
                                               num_upsample_blocks=self.num_upsampling_blocks_gen,
                                               use_binary_crossentropy=False,
                                               )

        padding = "valid"  # The original implementation used padding="same", however, this leads to discrepancies when using pytorch as a backend.
        self.disc_a = self.get_discriminator(name="discriminator_A", num_downsampling_blocks=self.num_downsampling_blocks_disc, filters=2 * self.filters, padding=padding)
        self.disc_b = self.get_discriminator(name="discriminator_B", num_downsampling_blocks=self.num_downsampling_blocks_disc, filters=2 * self.filters, padding=padding)

        # Create CycleGAN model
        model = CycleGanModel(
            generator_a=self.gen_a,
            generator_b=self.gen_b,
            discriminator_a=self.disc_a,
            discriminator_b=self.disc_b,
            image_pool_a=self.image_pool_a,
            image_pool_b=self.image_pool_b,
            lambda_cycle_a=self.lambda_cycle_a,
            lambda_cycle_b=self.lambda_cycle_b,
            lambda_identity_a=self.lambda_identity_a,
            lambda_identity_b=self.lambda_identity_b,
            full_cycle_gradients=self.full_cycle_gradients,
            cycle_noise_std=self.cycle_noise_std,
        )

        # Compile the model
        model.compile(
            gen_a_optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.5),
            gen_b_optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.5),
            disc_x_optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.5),
            disc_y_optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.5),
            gen_loss_fn=self.generator_loss_fn,
            disc_loss_fn=self.discriminator_loss_fn,
            cycle_loss_fn_a=self.cycle_loss_fn_a,
            cycle_loss_fn_b=self.cycle_loss_fn_b,
            identity_loss_fn_a=self.identity_loss_fn_a,
            identity_loss_fn_b=self.identity_loss_fn_b,
        )

        return model

    def start_training(self) -> CycleGanModel:
        if not os.path.isdir(os.path.join(self.model_dir, self.prefix)):
            os.makedirs(os.path.join(self.model_dir, self.prefix))
        if not os.path.isdir(os.path.join(self.work_dir, 'images', self.prefix)):
            os.makedirs(os.path.join(self.work_dir, 'images', self.prefix))

        self.decay_epoch = int(0.75 * self.epochs)

        self.test_a = self.load_images(self.test_a, scale_for_binary_crossentropy=False, invert=self.invert_images)
        self.test_b = self.load_images(self.test_b, scale_for_binary_crossentropy=self.use_binary_crossentropy)
        if not self.use_data_loader:
            self.train_a = self.load_images(self.train_a, scale_for_binary_crossentropy=False, invert=self.invert_images)
            self.train_b = self.load_images(self.train_b, scale_for_binary_crossentropy=self.use_binary_crossentropy)

        self.data = DataLoader(self.train_a, self.train_b, batch_size=self.batch_size, use_dataloader=self.use_data_loader, scale_for_binary_crossentropy=self.use_binary_crossentropy, invert_images=self.invert_images)

        # Image pools for the discriminators
        self.image_pool_a = ImagePool(pool_size=self.image_pool_size, image_shape=self.image_shape)
        self.image_pool_b = ImagePool(pool_size=self.image_pool_size, image_shape=self.image_shape)

        # Create the model
        self.model = self.create_model()

        # Callbacks
        plotter = GANMonitor(self.test_a, self.test_b, output_dir=os.path.join(self.work_dir, 'images', self.prefix), num_img=2)
        checkpoint_filepath = os.path.join(self.model_dir, self.prefix, 'checkpoints_{epoch:03d}.keras')
        model_checkpoint_callback = keras.callbacks.ModelCheckpoint(filepath=checkpoint_filepath)
        csv_logger = keras.callbacks.CSVLogger(os.path.join(self.model_dir, self.prefix, 'training_log.csv'), separator=';', append=True)
        callbacks_list = [plotter,
                          model_checkpoint_callback,
                          csv_logger]
        if self.use_linear_decay:
            # NB: keras.callbacks.LearningRateScheduler only changes model.optimizer, which is not used by CycleGanModel (it has 4 separate optimizers)
            rate_scheduler = MultiOptimizerLearningRateScheduler(self.linear_decay, optimizer_names=('gen_a_optimizer', 'gen_b_optimizer', 'disc_a_optimizer', 'disc_b_optimizer'))
            # Insert before the CSV logger so that the logged learning rate is the one actually used
            callbacks_list.insert(0, rate_scheduler)

        # Train the model
        self.model.fit(
            self.data,
            batch_size=self.batch_size,
            epochs=self.epochs,
            callbacks=callbacks_list,
        )

        self.model.save(os.path.join(self.model_dir,  self.prefix, 'model.keras'))
        return self.model

    def run_inference(self, files: str, output_directory: str, source_domain: str, model: str | CycleGanModel | None = None, tile_images: bool = False, min_overlap: int = 2, manage_overlap_mode: int = 2, use_gpu: bool = False) -> None:
        if self.model is None:
            if model is None:
                # Load the most recent model (directory names are timestamps, so sort them; os.listdir order is arbitrary)
                self.model = keras.models.load_model(os.path.join(self.model_dir, sorted(os.listdir(self.model_dir))[-1], 'model.keras'))
            elif isinstance(model, str):
                # Load the specified model
                self.model = keras.models.load_model(model)
            else:
                self.model = model

        if 'a' in source_domain.lower():
            generator_model = self.model.gen_a
        else:
            generator_model = self.model.gen_b

        # Use the same normalization as during training (masks are scaled to [0, 1] when binary crossentropy is used)
        normalization_range = (0, 1) if ('b' in source_domain.lower() and self.use_binary_crossentropy) else (-1, 1)
        input_files_all = HelperFunctions.load_and_preprocess_images(files, normalization_range=normalization_range, return_as_numpy=False)
        file_names = HelperFunctions.get_image_file_paths_from_directory(files)

        for j, inp in enumerate(tqdm(input_files_all)):
            input_files = np.array([inp])

            if not tile_images and tuple(input_files[0].shape[:2]) != tuple(self.image_shape[:2]):
                self.image_shape = input_files[0].shape
                model_new = self.create_model()
                if 'a' in source_domain.lower():
                    generator_model_new = model_new.gen_a
                else:
                    generator_model_new = model_new.gen_b
                generator_model_new.set_weights(generator_model.get_weights())
                generator_model = generator_model_new

            if os.environ["KERAS_BACKEND"] == 'torch':
                if use_gpu:
                    device = torch.device('cuda')
                else:
                    device = torch.device('cpu')
                generator_model.to(device)

            if use_gpu:
                device = 'gpu:0'
            else:
                device = 'cpu'

            with keras.device(device):
                for i in range(0, input_files.shape[0]):
                    input_file = input_files[i]
                    if 'a' in source_domain.lower() and self.invert_images:
                        input_file *= -1
                    if tile_images:
                        tiles = np.asarray(HelperFunctions.tile_image(input_file, tile_size_w=self.image_shape[1], tile_size_h=self.image_shape[0], min_overlap=min_overlap))  # image_shape is (height, width, channels)
                        # prediction = np.asarray([keras.ops.convert_to_numpy(self._generate_image(generator_model, img.reshape(1, img.shape[0], img.shape[1], img.shape[2]), device))[0] for img in tiles])
                        prediction = np.asarray([keras.ops.convert_to_numpy(generator_model(img.reshape(1, img.shape[0], img.shape[1], img.shape[2]), training=False))[0] for img in tiles])
                        img = HelperFunctions.stitch_image(prediction, input_file.shape[1], input_file.shape[0], min_overlap=min_overlap, manage_overlap_mode=manage_overlap_mode)
                    else:
                        # prediction = keras.ops.convert_to_numpy(self._generate_image(generator_model, input_file.reshape(1, input_file.shape[0], input_file.shape[1], input_file.shape[2]), device))
                        prediction = keras.ops.convert_to_numpy(generator_model(input_file.reshape(1, input_file.shape[0], input_file.shape[1], input_file.shape[2]), training=False))
                        img = prediction[0].copy()
                    img = img[:, :, 0]
                    if 'b' in source_domain.lower() and self.invert_images:
                        img *= -1
                    img -= np.min(img)
                    img /= np.max(img)
                    img *= 255
                    img = img.astype(np.uint8)
                    Image.fromarray(img).save(os.path.join(output_directory, os.path.split(file_names[j])[-1]))

    @staticmethod
    def load_images(image_list: str | Sequence[str], scale_for_binary_crossentropy: bool = False, invert: bool = False) -> np.ndarray:
        if scale_for_binary_crossentropy:
            r = (0, 1)
        else:
            r = (-1, 1)
        images = HelperFunctions.load_and_preprocess_images(input_dir_or_filelist=image_list, threshold_value=None, normalization_range=r, output_channels=1, contrast_optimization_range=None)

        if invert:
            images *= -1.0

        return images

    def generator_loss_fn(self, fake: Tensor) -> Tensor:
        fake_loss = self.adv_loss_fn(keras.ops.ones_like(fake), fake)
        return fake_loss

    def discriminator_loss_fn(self, real: Tensor, fake: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # One-sided label smoothing (only the labels of real images are smoothed, see Salimans et al., 2016)
        real_loss = self.adv_loss_fn(keras.ops.ones_like(real) * (1.0 - self.label_smoothing_factor), real)
        fake_loss = self.adv_loss_fn(keras.ops.zeros_like(fake), fake)
        return (real_loss + fake_loss) * 0.5, real_loss, fake_loss

    def linear_decay(self, epoch: int, current_lr: float | None) -> float:
        if epoch < self.decay_epoch:
            return self.learning_rate
        power = 1  # 1 -> Linear Decay
        initial_lrate = self.learning_rate
        decay = (1 - ((epoch-self.decay_epoch) / float(self.epochs-self.decay_epoch))) ** power
        lrate = initial_lrate * decay
        return lrate

    ########################
    # Network Architecture #
    ########################

    def residual_block(self, input_tensor: Tensor, activation: keras.layers.Layer, kernel_size: tuple[int, int] = (3, 3), strides: tuple[int, int] = (1, 1), padding: str = "valid", use_bias: bool = False) -> Tensor:
        dim = input_tensor.shape[-1]

        x = ReflectionPadding2D()(input_tensor)
        x = keras.layers.Conv2D(dim, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)(x)
        # x = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = activation(x)

        x = ReflectionPadding2D()(x)
        x = keras.layers.Conv2D(dim, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)(x)
        # x = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.add([input_tensor, x])
        return x

    def downsample(self, x: Tensor, filters: int, activation: keras.layers.Layer | None, kernel_size: tuple[int, int] = (3, 3), strides: tuple[int, int] = (2, 2), padding: str = "same", use_bias: bool = False) -> Tensor:
        x = keras.layers.Conv2D(filters, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)(x)
        # x = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        if activation:
            x = activation(x)
        return x

    def upsample(self, x: Tensor, filters: int, activation: keras.layers.Layer | None, kernel_size: tuple[int, int] = (3, 3), strides: tuple[int, int] = (2, 2), padding: str = "same", use_bias: bool = False) -> Tensor:
        if self.use_resize_convolution:
            x = keras.layers.UpSampling2D(size=(2, 2))(x)  # Nearest neighbor upsampling
            x = ReflectionPadding2D()(x)
            x = keras.layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=1, padding='valid', use_bias=use_bias)(x)
        else:
            x = keras.layers.Conv2DTranspose(filters, kernel_size, strides=strides, padding=padding, kernel_initializer=self.kernel_init, use_bias=use_bias)(x)
        # x = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        if activation:
            x = activation(x)
        return x

    def get_resnet_generator(self, filters: int = 64, num_downsampling_blocks: int = 2, num_residual_blocks: int = 9, num_upsample_blocks: int = 2, name: str = "generator", use_binary_crossentropy: bool = False, padding: str = "same") -> keras.Model:
        # Input
        img_input = keras.layers.Input(shape=self.image_shape, name=name + "_img_input")

        # Make sure the input has a size that can be downsampled at least num_downsampling_blocks times (if not, use reflection padding)
        padding_height = ((2 ** num_downsampling_blocks - img_input.shape[1] % 2 ** num_downsampling_blocks) % 2 ** num_downsampling_blocks)
        padding_width = ((2 ** num_downsampling_blocks - img_input.shape[2] % 2 ** num_downsampling_blocks) % 2 ** num_downsampling_blocks)
        x = ReflectionPadding2D(padding=(padding_width, padding_height))(img_input)
        x = ReflectionPadding2D(padding=(6, 6))(x)

        # x = ReflectionPadding2D(padding=(6, 6))(img_input)
        # 7 x 7 Convolution
        x = keras.layers.Conv2D(filters, (7, 7), kernel_initializer=self.kernel_init, use_bias=False)(x)
        # x = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.Activation("relu")(x)

        # Downsampling
        for _ in range(num_downsampling_blocks):
            filters *= 2
            x = self.downsample(x, filters=filters, activation=keras.layers.Activation("relu"), padding=padding)

        # Residual blocks
        for _ in range(num_residual_blocks):
            x = self.residual_block(x, activation=keras.layers.Activation("relu"))

        # Upsampling
        for _ in range(num_upsample_blocks):
            filters //= 2
            x = self.upsample(x, filters, activation=keras.layers.Activation("relu"), padding=padding)

        # Final block
        x = ReflectionPadding2D(padding=(6, 6))(x)
        x = keras.layers.Conv2D(self.image_shape[-1], (7, 7), padding="valid")(x)
        # Remove the padding that was added at the input (must mirror the split in ReflectionPadding2D). Without this, the output is larger than the input and shifted by padding//2 pixels w.r.t. the input image.
        if padding_height > 0 or padding_width > 0:
            x = keras.layers.Cropping2D(cropping=((padding_height // 2, padding_height // 2 + padding_height % 2), (padding_width // 2, padding_width // 2 + padding_width % 2)))(x)

        if self.use_skip_connection:
            shortcut = img_input
            shortcut = keras.layers.Conv2D(filters, (1, 1), kernel_initializer=self.kernel_init, activation=None, use_bias=False)(shortcut)
            # shortcut = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(shortcut, training=True)
            shortcut = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(shortcut, training=True)
            shortcut = keras.layers.Activation("relu")(shortcut)

            out = ReflectionPadding2D()(img_input)
            out = keras.layers.Conv2D(filters, (3, 3), kernel_initializer=self.kernel_init, use_bias=False)(out)
            # out = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.Activation("relu")(out)

            out = keras.layers.add([shortcut, out])
            # out = tfa.layers.InstanceNormalization(axis=3, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.Activation("relu")(out)

            x = keras.layers.concatenate([out, x], axis=3)
            x = keras.layers.Conv2D(self.image_shape[-1], (1, 1), kernel_initializer=self.kernel_init, activation=None, use_bias=False)(x)

        if use_binary_crossentropy:
            x = keras.layers.Activation("sigmoid", name=f'output_{name}')(x)
        else:
            x = keras.layers.Activation("tanh", name=f'output_{name}')(x)

        model = keras.models.Model(img_input, x, name=name)
        return model

    def get_discriminator(self, filters: int = 32, num_downsampling_blocks: int = 3, name: str = "discriminator", padding: str = "same") -> keras.Model:
        img_input = keras.layers.Input(shape=self.image_shape, name=name + "_img_input")
        if self.gaussian_noise_value > 0:
            x = keras.layers.GaussianNoise(self.gaussian_noise_value)(img_input)
            x = keras.layers.Conv2D(filters, (4, 4), strides=(2, 2), padding=padding, kernel_initializer=self.kernel_init)(x)
        else:
            x = keras.layers.Conv2D(filters, (4, 4), strides=(2, 2), padding=padding, kernel_initializer=self.kernel_init)(img_input)

        x = keras.layers.LeakyReLU(0.2)(x)

        for num_downsample_block in range(num_downsampling_blocks):
            filters *= 2
            if num_downsample_block < 3:
                if self.gaussian_noise_value > 0:
                    x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)
                x = self.downsample(x, filters=filters, activation=keras.layers.LeakyReLU(0.2), kernel_size=(4, 4), strides=(2, 2), padding=padding)
            else:
                if self.gaussian_noise_value > 0:
                    x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)
                x = self.downsample(x, filters=filters, activation=keras.layers.LeakyReLU(0.2), kernel_size=(4, 4), strides=(1, 1), padding=padding)

        if self.gaussian_noise_value > 0:
            x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)
        x = keras.layers.Conv2D(1, (4, 4), strides=(1, 1), padding=padding, kernel_initializer=self.kernel_init, name=f'output_{name}')(x)

        model = keras.models.Model(inputs=img_input, outputs=x, name=name)
        return model


class DataLoader(keras.utils.Sequence):
    def __init__(self, train_a: np.ndarray | list[str], train_b: np.ndarray | list[str], batch_size: int = 1, use_dataloader: bool = False, scale_for_binary_crossentropy: bool = False, invert_images: bool = False, **kwargs) -> None:
        super(DataLoader, self).__init__(**kwargs)
        self.batch_size = batch_size
        self.train_a = train_a
        self.train_b = train_b
        self.use_dataloader = use_dataloader
        self.scale_for_binary_crossentropy = scale_for_binary_crossentropy
        self.invert_images = invert_images

    def __len__(self) -> int:
        return int(min(len(self.train_a), len(self.train_b)) / float(self.batch_size))

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        real_images_a = self.train_a[idx * self.batch_size:(idx + 1) * self.batch_size]
        real_images_b = self.train_b[idx * self.batch_size:(idx + 1) * self.batch_size]

        if self.use_dataloader:
            real_images_a = CycleGAN.load_images(real_images_a, False, invert=self.invert_images)
            real_images_b = CycleGAN.load_images(real_images_b, self.scale_for_binary_crossentropy)

        return np.asarray(real_images_a), np.asarray(real_images_b)
        
    def on_epoch_end(self) -> None:
        np.random.shuffle(self.train_a)
        np.random.shuffle(self.train_b)


@keras.saving.register_keras_serializable()
class CycleGanModel(keras.Model):
    def __init__(self, generator_a: keras.Model, generator_b: keras.Model, discriminator_a: keras.Model, discriminator_b: keras.Model, image_pool_a: ImagePool | None = None, image_pool_b: ImagePool | None = None, lambda_cycle_a: float = 10.0, lambda_cycle_b: float = 10.0, lambda_identity_a: float = 0.5, lambda_identity_b: float = 0.5, full_cycle_gradients: bool = False, cycle_noise_std: float = 0.0, **kwargs) -> None:
        super(CycleGanModel, self).__init__(**kwargs)
        self.gen_a = generator_a
        self.gen_b = generator_b
        self.disc_a = discriminator_a
        self.disc_b = discriminator_b
        self.lambda_cycle_a = lambda_cycle_a
        self.lambda_cycle_b = lambda_cycle_b
        self.lambda_identity_a = lambda_identity_a
        self.lambda_identity_b = lambda_identity_b
        self.full_cycle_gradients = full_cycle_gradients
        # Plain python object (not a layer), so that its random state is not tracked/saved with the model weights
        self.cycle_noise = GaussianNoiseGenerator(cycle_noise_std)

        self.use_identity_loss = lambda_identity_a > 0 or lambda_identity_b > 0

        self.gen_a_optimizer = None
        self.gen_b_optimizer = None
        self.disc_a_optimizer = None
        self.disc_b_optimizer = None
        self.generator_loss_fn = None
        self.discriminator_loss_fn = None
        self.cycle_loss_fn_a = None
        self.cycle_loss_fn_b = None
        self.identity_loss_fn_a = None
        self.identity_loss_fn_b = None

        self.image_pool_a = image_pool_a
        self.image_pool_b = image_pool_b

        if self.image_pool_a is None:
            self.image_pool_a = ImagePool(pool_size=0)
        if self.image_pool_b is None:
            self.image_pool_b = ImagePool(pool_size=0)

        self.losses_log = {'d_a': [], 'd_b': [], 'd_fake_a': [], 'd_real_a': [], 'd_fake_b': [], 'd_real_b': [], 'g_a': [], 'g_b': [], 'g_adv_a': [], 'g_adv_b': [], 'g_cyc_a': [], 'g_cyc_b': [], 'g_id_a': [], 'g_id_b': []}
        self.d_a_loss_tracker = keras.metrics.Mean(name="d_a")
        self.d_b_loss_tracker = keras.metrics.Mean(name="d_b")
        self.d_fake_a_loss_tracker = keras.metrics.Mean(name="d_fake_a")
        self.d_fake_b_loss_tracker = keras.metrics.Mean(name="d_fake_b")
        self.d_real_a_loss_tracker = keras.metrics.Mean(name="d_real_a")
        self.d_real_b_loss_tracker = keras.metrics.Mean(name="d_real_b")
        self.g_a_loss_tracker = keras.metrics.Mean(name="g_a")
        self.g_b_loss_tracker = keras.metrics.Mean(name="g_b")
        self.g_adv_a_loss_tracker = keras.metrics.Mean(name="g_adv_a")
        self.g_adv_b_loss_tracker = keras.metrics.Mean(name="g_adv_b")
        self.g_cyc_a_loss_tracker = keras.metrics.Mean(name="g_cyc_a")
        self.g_cyc_b_loss_tracker = keras.metrics.Mean(name="g_cyc_b")
        self.g_id_a_loss_tracker = keras.metrics.Mean(name="g_id_a")
        self.g_id_b_loss_tracker = keras.metrics.Mean(name="g_id_b")

        self.built = True

    @property
    def metrics(self) -> list[keras.metrics.Metric]:
        return [self.d_a_loss_tracker, self.d_b_loss_tracker, self.d_fake_a_loss_tracker, self.d_fake_b_loss_tracker, self.d_real_a_loss_tracker, self.d_real_b_loss_tracker, self.g_a_loss_tracker, self.g_b_loss_tracker, self.g_adv_a_loss_tracker, self.g_adv_b_loss_tracker, self.g_cyc_a_loss_tracker, self.g_cyc_b_loss_tracker, self.g_id_a_loss_tracker, self.g_id_b_loss_tracker]

    def compile(self, gen_a_optimizer: keras.optimizers.Optimizer, gen_b_optimizer: keras.optimizers.Optimizer, disc_x_optimizer: keras.optimizers.Optimizer, disc_y_optimizer: keras.optimizers.Optimizer, disc_loss_fn: Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor]], gen_loss_fn: Callable[[Tensor], Tensor], cycle_loss_fn_a: keras.losses.Loss = keras.losses.MeanAbsoluteError(), cycle_loss_fn_b: keras.losses.Loss = keras.losses.MeanAbsoluteError(), identity_loss_fn_a: keras.losses.Loss = keras.losses.MeanAbsoluteError(), identity_loss_fn_b: keras.losses.Loss = keras.losses.MeanAbsoluteError(), **kwargs) -> None:
        super(CycleGanModel, self).compile(**kwargs)
        self.gen_a_optimizer = gen_a_optimizer
        self.gen_b_optimizer = gen_b_optimizer
        self.disc_a_optimizer = disc_x_optimizer
        self.disc_b_optimizer = disc_y_optimizer
        self.generator_loss_fn = gen_loss_fn
        self.discriminator_loss_fn = disc_loss_fn
        self.cycle_loss_fn_a = cycle_loss_fn_a
        self.cycle_loss_fn_b = cycle_loss_fn_b
        self.identity_loss_fn_a = identity_loss_fn_a
        self.identity_loss_fn_b = identity_loss_fn_b

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                'gen_a': self.gen_a,
                'gen_b': self.gen_b,
                'disc_a': self.disc_a,
                'disc_b': self.disc_b,
            }
        )
        return config

    @classmethod
    def from_config(cls, config: dict) -> CycleGanModel:
        # Hack for manually deserializing nested objects (in this case keras.initializers.GlorotUniform(seed=keras.random.SeedGenerator(0)))
        for net in ('gen_a', 'gen_b', 'disc_a', 'disc_b'):
            for i in range(0, len(config[net]['config']['layers'])):
                if 'kernel_initializer' in config[net]['config']['layers'][i]['config'].keys():
                    config[net]['config']['layers'][i]['config']['kernel_initializer']['config']['seed'] = keras.saving.deserialize_keras_object(config[net]['config']['layers'][i]['config']['kernel_initializer']['config']['seed'])

        generator_a = keras.saving.deserialize_keras_object(config.pop('gen_a'))
        generator_b = keras.saving.deserialize_keras_object(config.pop('gen_b'))
        discriminator_a = keras.saving.deserialize_keras_object(config.pop('disc_a'))
        discriminator_b = keras.saving.deserialize_keras_object(config.pop('disc_b'))
        return cls(generator_a=generator_a, generator_b=generator_b, discriminator_a=discriminator_a, discriminator_b=discriminator_b, **config)

    def train_step(self, batch_data: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
        if os.environ["KERAS_BACKEND"] == "torch":
            return self.train_step_torch(batch_data)
        elif os.environ["KERAS_BACKEND"] == "tensorflow":
            return self.train_step_tensorflow(batch_data)
        else:
            raise NotImplementedError('Unsupported backend. Please make sure the environment variable "KERAS_BACKEND" is set either to "tensorflow" or to "torch".')

    def train_step_torch(self, batch_data: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
        # a = EM Images, b = Masks
        real_a, real_b = batch_data

        # Train the Generators
        # a to fake b
        fake_b = self.gen_a(real_a, training=True)
        # b to fake a
        fake_a = self.gen_b(real_b, training=True)

        # Cycle (x to fake y to fake x): x -> y -> x (optionally with noise added to the fake mask to prevent steganography)
        cycled_a = self.gen_b(self.cycle_noise(fake_b), training=True)
        # Cycle (y to fake x to fake y) y -> x -> y
        cycled_b = self.gen_a(fake_a, training=True)

        # Identity mapping
        if self.use_identity_loss:
            same_a = self.gen_b(real_a, training=True)
            same_b = self.gen_a(real_b, training=True)

        # Discriminator output
        disc_fake_a = self.disc_a(fake_a, training=True)
        disc_fake_b = self.disc_b(fake_b, training=True)

        # Generator adversarial loss
        adv_loss_a = self.generator_loss_fn(disc_fake_b)
        adv_loss_b = self.generator_loss_fn(disc_fake_a)

        # Generator cycle loss
        cycle_loss_a = self.cycle_loss_fn_a(real_b, cycled_b) * self.lambda_cycle_a
        cycle_loss_b = self.cycle_loss_fn_b(real_a, cycled_a) * self.lambda_cycle_b

        # Generator identity loss
        if self.use_identity_loss:
            id_loss_a = (self.identity_loss_fn_a(real_b, same_b) * self.lambda_cycle_a * self.lambda_identity_a)
            id_loss_b = (self.identity_loss_fn_b(real_a, same_a) * self.lambda_cycle_b * self.lambda_identity_b)
        else:
            id_loss_a = 0
            id_loss_b = 0

        # Total generator loss
        total_gen_loss_a = adv_loss_a + cycle_loss_a + id_loss_a
        total_gen_loss_b = adv_loss_b + cycle_loss_b + id_loss_b

        # Get the gradients for the generators and update the weights (torch.autograd.grad only computes the requested gradients, so the behavior is identical to the tensorflow backend)
        params_a = [v.value for v in self.gen_a.trainable_weights]
        params_b = [v.value for v in self.gen_b.trainable_weights]
        if self.full_cycle_gradients:
            grads = torch.autograd.grad(total_gen_loss_a + total_gen_loss_b, params_a + params_b, allow_unused=True)
            grads_a, grads_b = grads[:len(params_a)], grads[len(params_a):]
        else:
            grads_a = torch.autograd.grad(total_gen_loss_a, params_a, retain_graph=True, allow_unused=True)
            grads_b = torch.autograd.grad(total_gen_loss_b, params_b, allow_unused=True)

        with torch.no_grad():
            self.gen_a_optimizer.apply(list(grads_a), self.gen_a.trainable_weights)
            self.gen_b_optimizer.apply(list(grads_b), self.gen_b.trainable_weights)

        # Train the Discriminators
        disc_real_a = self.disc_a(real_a, training=True)
        disc_fake_a = self.disc_a(self.image_pool_a.query(fake_a.detach().clone()), training=True)

        disc_real_b = self.disc_b(real_b, training=True)
        disc_fake_b = self.disc_b(self.image_pool_b.query(fake_b.detach().clone()), training=True)

        # Discriminator loss
        total_disc_a_loss, disc_a_loss_real, disc_a_loss_fake = self.discriminator_loss_fn(disc_real_a, disc_fake_a)
        total_disc_b_loss, disc_b_loss_real, disc_b_loss_fake = self.discriminator_loss_fn(disc_real_b, disc_fake_b)

        # Zero the gradients
        self.disc_a.zero_grad()
        self.disc_b.zero_grad()

        # Get the gradients for the discriminators and update the weights
        total_disc_a_loss.backward()
        total_disc_b_loss.backward()
        with torch.no_grad():
            self.disc_a_optimizer.apply([v.value.grad for v in self.disc_a.trainable_weights], self.disc_a.trainable_weights)
        with torch.no_grad():
            self.disc_b_optimizer.apply([v.value.grad for v in self.disc_b.trainable_weights], self.disc_b.trainable_weights)

        # Update metrics and return their value.
        self.d_a_loss_tracker.update_state(total_disc_a_loss)
        self.d_b_loss_tracker.update_state(total_disc_b_loss)
        self.d_fake_a_loss_tracker.update_state(disc_a_loss_fake)
        self.d_fake_b_loss_tracker.update_state(disc_b_loss_fake)
        self.d_real_a_loss_tracker.update_state(disc_a_loss_real)
        self.d_real_b_loss_tracker.update_state(disc_b_loss_real)
        self.g_a_loss_tracker.update_state(total_gen_loss_a)
        self.g_b_loss_tracker.update_state(total_gen_loss_b)
        self.g_adv_a_loss_tracker.update_state(adv_loss_a)
        self.g_adv_b_loss_tracker.update_state(adv_loss_b)
        self.g_cyc_a_loss_tracker.update_state(cycle_loss_a)
        self.g_cyc_b_loss_tracker.update_state(cycle_loss_b)
        self.g_id_a_loss_tracker.update_state(id_loss_a)
        self.g_id_b_loss_tracker.update_state(id_loss_b)

        return {m.name: m.result() for m in self.metrics}

    def train_step_tensorflow(self, batch_data: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
        # x = EM Images, y = Masks
        real_a, real_b = batch_data

        # Train the Generators
        with tf.GradientTape(persistent=True) as tape:
            # a = EM Images, b = Masks
            real_a, real_b = batch_data

            # Train the Generators
            # a to fake b
            fake_b = self.gen_a(real_a, training=True)
            # b to fake a
            fake_a = self.gen_b(real_b, training=True)

            # Cycle (x to fake y to fake x): x -> y -> x (optionally with noise added to the fake mask to prevent steganography)
            cycled_a = self.gen_b(self.cycle_noise(fake_b), training=True)
            # Cycle (y to fake x to fake y) y -> x -> y
            cycled_b = self.gen_a(fake_a, training=True)

            # Identity mapping
            if self.use_identity_loss:
                same_a = self.gen_b(real_a, training=True)
                same_b = self.gen_a(real_b, training=True)

            # Discriminator output
            disc_fake_a = self.disc_a(fake_a, training=True)
            disc_fake_b = self.disc_b(fake_b, training=True)

            # Generator adversarial loss
            adv_loss_a = self.generator_loss_fn(disc_fake_b)
            adv_loss_b = self.generator_loss_fn(disc_fake_a)

            # Generator cycle loss
            cycle_loss_a = self.cycle_loss_fn_a(real_b, cycled_b) * self.lambda_cycle_a
            cycle_loss_b = self.cycle_loss_fn_b(real_a, cycled_a) * self.lambda_cycle_b

            # Generator identity loss
            if self.use_identity_loss:
                id_loss_a = (self.identity_loss_fn_a(real_b, same_b) * self.lambda_cycle_a * self.lambda_identity_a)
                id_loss_b = (self.identity_loss_fn_b(real_a, same_a) * self.lambda_cycle_b * self.lambda_identity_b)
            else:
                id_loss_a = 0
                id_loss_b = 0

            # Total generator loss
            total_gen_loss_a = adv_loss_a + cycle_loss_a + id_loss_a
            total_gen_loss_b = adv_loss_b + cycle_loss_b + id_loss_b
            total_gen_loss = total_gen_loss_a + total_gen_loss_b

        # Get the gradients for the generators and update the weights
        if self.full_cycle_gradients:
            grads_a = tape.gradient(total_gen_loss, self.gen_a.trainable_variables)
            grads_b = tape.gradient(total_gen_loss, self.gen_b.trainable_variables)
        else:
            grads_a = tape.gradient(total_gen_loss_a, self.gen_a.trainable_variables)
            grads_b = tape.gradient(total_gen_loss_b, self.gen_b.trainable_variables)
        del tape
        self.gen_a_optimizer.apply(grads_a, self.gen_a.trainable_variables)
        self.gen_b_optimizer.apply(grads_b, self.gen_b.trainable_variables)

        # Train the Discriminators
        with tf.GradientTape(persistent=True) as tape:
            disc_real_a = self.disc_a(real_a, training=True)
            disc_fake_a = self.disc_a(self.image_pool_a.query(keras.ops.copy(tf.stop_gradient(fake_a))), training=True)

            disc_real_b = self.disc_b(real_b, training=True)
            disc_fake_b = self.disc_b(self.image_pool_b.query(keras.ops.copy(tf.stop_gradient(fake_b))), training=True)

            # Discriminator loss
            total_disc_a_loss, disc_a_loss_real, disc_a_loss_fake = self.discriminator_loss_fn(disc_real_a, disc_fake_a)
            total_disc_b_loss, disc_b_loss_real, disc_b_loss_fake = self.discriminator_loss_fn(disc_real_b, disc_fake_b)

        # Get the gradients for the discriminators and update the weights
        self.disc_a_optimizer.apply(tape.gradient(total_disc_a_loss, self.disc_a.trainable_variables), self.disc_a.trainable_variables)
        self.disc_b_optimizer.apply(tape.gradient(total_disc_b_loss, self.disc_b.trainable_variables), self.disc_b.trainable_variables)

        # Update metrics and return their value.
        self.d_a_loss_tracker.update_state(total_disc_a_loss)
        self.d_b_loss_tracker.update_state(total_disc_b_loss)
        self.d_fake_a_loss_tracker.update_state(disc_a_loss_fake)
        self.d_fake_b_loss_tracker.update_state(disc_b_loss_fake)
        self.d_real_a_loss_tracker.update_state(disc_a_loss_real)
        self.d_real_b_loss_tracker.update_state(disc_b_loss_real)
        self.g_a_loss_tracker.update_state(total_gen_loss_a)
        self.g_b_loss_tracker.update_state(total_gen_loss_b)
        self.g_adv_a_loss_tracker.update_state(adv_loss_a)
        self.g_adv_b_loss_tracker.update_state(adv_loss_b)
        self.g_cyc_a_loss_tracker.update_state(cycle_loss_a)
        self.g_cyc_b_loss_tracker.update_state(cycle_loss_b)
        self.g_id_a_loss_tracker.update_state(id_loss_a)
        self.g_id_b_loss_tracker.update_state(id_loss_b)

        return {m.name: m.result() for m in self.metrics}


class GANMonitor(keras.callbacks.Callback):
    """A callback to generate and save images after each epoch"""
    def __init__(self, test_a: np.ndarray, test_b: np.ndarray, output_dir: str, num_img: int = 2) -> None:
        super(GANMonitor, self).__init__()
        self.num_img = num_img
        self.test_a = test_a
        self.test_b = test_b
        self.output_dir = output_dir

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        self.plot_reconstruction(self.model, epoch+1, nex=self.num_img)

    @staticmethod
    def _to_uint8(img: np.ndarray) -> np.ndarray:
        """Rescales a copy of img to [0, 255] (does not modify the input array)."""
        img = np.asarray(img, dtype='float32').copy()
        img -= np.min(img)
        max_value = np.max(img)
        if max_value > 0:
            img /= max_value
        return (img * 255).astype(np.uint8)

    def plot_reconstruction(self, model: CycleGanModel, epoch: int, nex: int = 2) -> None:
        w = self.test_a.shape[2]
        h = self.test_a.shape[1]
        n = min(nex, len(self.test_a), len(self.test_b))
        img_aba = np.zeros((n * h, 4 * w, 3), dtype='uint8')
        img_bab = np.zeros_like(img_aba)
        brightness_factor_overlay = 0.7

        for i in range(0, n):
            img = self._to_uint8(self.test_a[i, :, :, 0])
            for j in range(0, 3):
                img_aba[i*h: (i+1)*h, 0: w, j] = img[:, :]

            prediction = model.gen_a(self.test_a[i:i + 1, :, :, :], training=False)
            img = self._to_uint8(keras.ops.convert_to_numpy(prediction)[0, :, :, 0])
            msk = (img > 127)
            for j in range(0, 3):
                img_aba[i*h: (i+1)*h, w: 2*w, j] = img[:, :]

            prediction = model.gen_b(prediction, training=False)
            img = self._to_uint8(keras.ops.convert_to_numpy(prediction)[0, :, :, 0])
            for j in range(0, 3):
                img_aba[i*h: (i+1)*h, 2*w: 3*w, j] = img[:, :]

            msk ^= ndimage.binary_erosion(msk, iterations=2)
            for j in range(0, 3):
                if j == 0:
                    img_aba[i*h: (i+1)*h, 3*w: 4*w, j] = np.maximum((img_aba[i*h: (i+1)*h, 0: w, 0]*brightness_factor_overlay).astype('uint8'), msk*255)
                else:
                    img_aba[i*h: (i+1)*h, 3*w: 4*w, j] = (img_aba[i*h: (i+1)*h, 0: w, 0]*brightness_factor_overlay).astype('uint8')

        Image.fromarray(img_aba).save(os.path.join(self.output_dir, 'A-B-A_Epoch_{:05d}.tif'.format(epoch)))

        for i in range(0, n):
            img = self._to_uint8(self.test_b[i, :, :, 0])
            msk = (img > 127)
            for j in range(0, 3):
                img_bab[i*h: (i+1)*h, 0: w, j] = img[:, :]

            prediction = model.gen_b(self.test_b[i:i + 1, :, :, :], training=False)
            img = self._to_uint8(keras.ops.convert_to_numpy(prediction)[0, :, :, 0])
            for j in range(0, 3):
                img_bab[i*h: (i+1)*h, w: 2*w, j] = img[:, :]

            prediction = model.gen_a(prediction, training=False)
            img = self._to_uint8(keras.ops.convert_to_numpy(prediction)[0, :, :, 0])
            for j in range(0, 3):
                img_bab[i*h: (i+1)*h, 2*w: 3*w, j] = img[:, :]

            msk ^= ndimage.binary_erosion(msk, iterations=2)
            for j in range(0, 3):
                if j == 0:
                    img_bab[i*h: (i+1)*h, 3*w: 4*w, j] = np.maximum((img_bab[i*h: (i+1)*h, w: 2*w, 0]*brightness_factor_overlay).astype('uint8'), msk*255)
                else:
                    img_bab[i*h: (i+1)*h, 3*w: 4*w, j] = (img_bab[i*h: (i+1)*h, w: 2*w, 0]*brightness_factor_overlay).astype('uint8')

        Image.fromarray(img_bab).save(os.path.join(self.output_dir, 'B-A-B_Epoch_{:05d}.tif'.format(epoch)))


class MultiOptimizerLearningRateScheduler(keras.callbacks.Callback):
    """Like keras.callbacks.LearningRateScheduler, but sets the learning rate of several optimizers that are attributes of the model.

    keras.callbacks.LearningRateScheduler only changes model.optimizer, which is not used in custom training loops with several optimizers (such as CycleGanModel).
    """
    def __init__(self, schedule: Callable[[int, float], float], optimizer_names: Sequence[str]) -> None:
        super(MultiOptimizerLearningRateScheduler, self).__init__()
        self.schedule = schedule
        self.optimizer_names = optimizer_names

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        for name in self.optimizer_names:
            optimizer = getattr(self.model, name)
            current_lr = float(keras.ops.convert_to_numpy(optimizer.learning_rate))
            optimizer.learning_rate = float(self.schedule(epoch, current_lr))

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        if logs is not None:
            logs['learning_rate'] = float(keras.ops.convert_to_numpy(getattr(self.model, self.optimizer_names[0]).learning_rate))


class GaussianNoiseGenerator:
    """Adds zero-mean Gaussian noise with standard deviation std to a tensor (identity if std <= 0).

    This is a plain python object (not a keras layer), so its random state is not tracked/saved as part of the model weights.
    """
    def __init__(self, std: float = 0.0, seed: int | None = None) -> None:
        self.std = float(std)
        self.seed_generator = keras.random.SeedGenerator(seed) if self.std > 0 else None

    def __call__(self, x: Tensor) -> Tensor:
        if self.std <= 0:
            return x
        return x + keras.random.normal(keras.ops.shape(x), mean=0.0, stddev=self.std, dtype=x.dtype, seed=self.seed_generator)


class ImagePool:
    """This class implements an image buffer that stores previously generated images.

    This buffer enables us to update discriminators using a history of generated images
    rather than the ones produced by the latest generators.

    The buffer is implemented with backend variables and tensor operations (instead of python lists and python random numbers), so that it also works
    inside compiled functions (e.g., tf.function/XLA, which is used by model.fit with the tensorflow backend). With python-side logic, the pool logic would
    only be executed once while tracing, and the compiled function would always return the current images.
    """

    def __init__(self, pool_size: int = 50, image_shape: tuple[int, int, int] | None = None, seed: int | None = None) -> None:
        """Initialize the ImagePool class

        Parameters:
            pool_size (int) -- the size of image buffer, if pool_size=0, no buffer will be created
            image_shape (tuple) -- shape (height, width, channels) of the images that will be stored (required if pool_size > 0)
            seed (int) -- optional seed for the random number generator
        """
        self.pool_size = int(pool_size)
        if self.pool_size > 0:  # create an empty pool
            assert image_shape is not None, 'image_shape is required when pool_size > 0'
            # One additional "dummy" slot (index pool_size) that receives all writes that should be discarded
            self.images = keras.Variable(initializer='zeros', shape=(self.pool_size + 1, ) + tuple(image_shape), dtype='float32', trainable=False, name='image_pool')
            # NB: int64 (not int32), because tensorflow places int32 variables in host (CPU) memory, which cannot be accessed from XLA-compiled code running on a GPU
            # (keras uses int64 for its own counters, e.g., the optimizer iterations and the random seed state, for the same reason)
            self.num_imgs = keras.Variable(initializer='zeros', shape=(), dtype='int64', trainable=False, name='image_pool_count')
            self.seed_generator = keras.random.SeedGenerator(seed)

    def query(self, images: Tensor) -> Tensor:
        """Return images from the pool.

        Parameters:
            images: the latest generated images from the generator

        Returns images from the buffer.

        While the buffer is not full, the current images are inserted into the buffer and returned.
        Once the buffer is full, for each image:
        By 50/100, the buffer will return the input image.
        By 50/100, the buffer will return an image previously stored in the buffer,
        and insert the current image into the buffer.
        """
        if self.pool_size == 0:  # if the buffer size is 0, do nothing
            return images

        images = keras.ops.cast(images, 'float32')
        batch_size = keras.ops.shape(images)[0]
        count = keras.ops.convert_to_tensor(self.num_imgs)

        position = count + keras.ops.arange(0, batch_size, dtype='int64')                                                      # Position of each image if the buffer is still being filled
        is_filling = keras.ops.less(position, self.pool_size)
        random_ids = keras.random.randint((batch_size, ), 0, self.pool_size, dtype='int64', seed=self.seed_generator)          # Random slot for swapping once the buffer is full
        use_stored = keras.ops.logical_and(keras.ops.logical_not(is_filling), keras.ops.greater(keras.random.uniform((batch_size, ), seed=self.seed_generator), 0.5))

        slots = keras.ops.where(is_filling, position, random_ids)
        stored_images = keras.ops.take(self.images, slots, axis=0)
        use_stored_expanded = keras.ops.reshape(use_stored, (-1, 1, 1, 1))
        return_images = keras.ops.where(use_stored_expanded, stored_images, images)

        # Write the current image to its slot if the buffer is being filled or if the stored image is returned (swapped), otherwise write to the dummy slot
        write = keras.ops.logical_or(is_filling, use_stored)
        write_slots = keras.ops.where(write, slots, self.pool_size)
        self.images.assign(keras.ops.scatter_update(keras.ops.convert_to_tensor(self.images), keras.ops.expand_dims(write_slots, -1), images))
        self.num_imgs.assign(keras.ops.minimum(count + keras.ops.cast(batch_size, 'int64'), self.pool_size))

        return return_images


if __name__ == '__main__':
    cycle_gan = CycleGAN(root_dir='./')
