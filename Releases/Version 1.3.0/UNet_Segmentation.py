from __future__ import annotations

import os
import random
from typing import Any, Sequence
import numpy as np
import math
from datetime import datetime
import time
import keras
from tqdm import tqdm
from PIL import Image

import HelperFunctions

Tensor = Any  # Backend tensor (tf.Tensor/torch.Tensor) or symbolic keras tensor

if os.environ["KERAS_BACKEND"] == "torch":
    import torch
elif os.environ["KERAS_BACKEND"] == "tensorflow":
    import tensorflow as tf
else:
    raise NotImplementedError('Unsupported backend. Please make sure the environment variable "KERAS_BACKEND" is set either to "tensorflow" or to "torch".')


def configure_gpus(allow_memory_growth: bool = True, use_gpus_no: Sequence[int] = (0, )) -> None:
    """GPU configuration (memory growth, warning for multiple GPUs). Only the GPUs selected in StartProcess.py are visible (environment variable CUDA_VISIBLE_DEVICES)."""
    if os.environ["KERAS_BACKEND"] == "tensorflow":
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                if allow_memory_growth:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                if len(gpus) > 1:
                    HelperFunctions.warn_multi_gpu_unsupported()
            except RuntimeError as e:
                # Visible devices must be set before GPUs have been initialized
                print(e)
    elif os.environ["KERAS_BACKEND"] == "torch" and torch.cuda.is_available() and len(use_gpus_no) > 1:
        HelperFunctions.warn_multi_gpu_unsupported()


@keras.saving.register_keras_serializable()
class WeightedBinaryCrossentropy(keras.losses.Loss):
    """Binary crossentropy in which the loss of positive (foreground) pixels is multiplied by positive_weight (for class balancing)."""

    def __init__(self, positive_weight: float = 1.0, from_logits: bool = True, name: str = 'weighted_bce', **kwargs) -> None:
        super(WeightedBinaryCrossentropy, self).__init__(name=name, **kwargs)
        self.positive_weight = float(positive_weight)
        self.from_logits = from_logits

    def call(self, y_true: Tensor, y_pred: Tensor) -> Tensor:
        y_true = keras.ops.cast(y_true, y_pred.dtype)
        weights = y_true * (self.positive_weight - 1.0) + 1.0
        bce = keras.ops.expand_dims(keras.losses.binary_crossentropy(y_true, y_pred, from_logits=self.from_logits), -1)
        return bce * weights

    def get_config(self) -> dict:
        config = super(WeightedBinaryCrossentropy, self).get_config()
        config.update({'positive_weight': self.positive_weight, 'from_logits': self.from_logits})
        return config


@keras.saving.register_keras_serializable()
def mae_from_logits(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Mean absolute error between the masks and the predicted probabilities (sigmoid of the logits)."""
    y_true = keras.ops.cast(y_true, y_pred.dtype)
    return keras.ops.mean(keras.ops.abs(y_true - keras.ops.sigmoid(y_pred)), axis=-1)


@keras.saving.register_keras_serializable()
def mae_from_logits_softmax(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Mean absolute error between the masks and the predicted probabilities (softmax of the logits)."""
    y_true = keras.ops.cast(y_true, y_pred.dtype)
    return keras.ops.mean(keras.ops.abs(y_true - keras.ops.softmax(y_pred, axis=-1)), axis=-1)


def _as_list(directories: str | os.PathLike | Sequence[str]) -> list[str]:
    """Returns a single directory or a sequence of directories as a list."""
    return [directories] if isinstance(directories, (str, os.PathLike)) else list(directories)


class ImageDataset:
    def __init__(self, image_dir: str | Sequence[str], mask_dir: str | Sequence[str], contrast_optimization_range: tuple[float, float] | None = (0.5, 99.5), use_brightness_and_contrast_augmentation: bool = False, output_channels: int = 1) -> None:
        """image_dir and mask_dir can be single directories or lists of directories (e.g., one per particle type); the masks for the images in image_dir[i] are in mask_dir[i]."""
        self.image_ids = []
        self.image_info = {}
        self.type = ''
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_dirs = _as_list(image_dir)
        self.mask_dirs = _as_list(mask_dir)
        assert len(self.image_dirs) == len(self.mask_dirs), 'There has to be one mask directory for every image directory.'
        self.contrast_optimization_range = contrast_optimization_range
        self.use_brightness_and_contrast_augmentation = use_brightness_and_contrast_augmentation
        self.output_channels = output_channels

    def add_image(self, image_id: str, path: str, mask: str, augmentation: int) -> None:
        self.image_info[image_id] = {'id': image_id, 'image_path': path, 'mask_path': mask, 'augmentation': augmentation}
        self.image_ids.append(image_id)

    def initialize_images(self, subset: str, train_val_split: float = 0.8, seed: int = 1234) -> None:
        """Load a subset of the image dataset."""

        # Add images
        images = []
        # (image path, mask directory) pairs of all image directories, shuffled together
        all_images = [(image_path, mask_dir) for image_dir, mask_dir in zip(self.image_dirs, self.mask_dirs) for image_path in HelperFunctions.get_image_file_paths_from_directory(image_dir)]
        random.Random(seed).shuffle(all_images)

        # Train or validation dataset?
        assert subset in ["train", "val"]

        self.type = subset

        if subset == "train":
            images = all_images[:int(train_val_split * len(all_images))]

        elif subset == "val":
            images = all_images[int(train_val_split * len(all_images)):]

        num_missing_masks = 0
        for i in range(0, len(images)):
            image_path, mask_dir = images[i]
            mask_path = os.path.join(mask_dir, os.path.split(image_path)[-1])
            if not os.path.isfile(mask_path):  # e.g., image/mask pairs that were rejected by HelperFunctions.filter_gan_masks
                num_missing_masks += 1
                continue

            for j in range(0, 4):
                self.add_image(
                    image_id='{:05d}'.format(i) + '_augmentation_' + str(j),
                    path=image_path,
                    mask=mask_path,
                    augmentation=j,
                )

        if num_missing_masks > 0:
            print(f'Skipped {num_missing_masks} images in the {subset} set without a corresponding mask.')

    def load_from_file(self, image_ids: str | Sequence[str], is_mask: bool) -> np.ndarray:
        """
        Load images from file
        """
        images = []
        if isinstance(image_ids, str):
            image_ids = [image_ids, ]

        for image_id in image_ids:
            info = self.image_info[image_id]
            augmentation = info['augmentation']

            # Load image
            if is_mask:
                image = HelperFunctions.load_and_preprocess_images(info['mask_path'], normalization_range=(0, 1), threshold_value=0.5, output_channels=self.output_channels)[0]
            else:
                if self.type == 'train':
                    if self.use_brightness_and_contrast_augmentation:
                        c_opt = random.random()*2
                        image = HelperFunctions.load_and_preprocess_images(info['image_path'], normalization_range=(0-random.random(), 1+random.random()), contrast_optimization_range=(c_opt, c_opt+98))[0]
                        image -= np.min(image)
                        image /= np.max(image)
                    else:
                        image = HelperFunctions.load_and_preprocess_images(info['image_path'], normalization_range=(0, 1), contrast_optimization_range=self.contrast_optimization_range)[0]
                else:
                    image = HelperFunctions.load_and_preprocess_images(info['image_path'], normalization_range=(0, 1), contrast_optimization_range=self.contrast_optimization_range)[0]

            if augmentation == 1:
                image = np.fliplr(image)
            elif augmentation == 2:
                image = np.flipud(image)
            elif augmentation == 3:
                image = np.fliplr(np.flipud(image))
            images.append(image)

        return np.asarray(images, dtype='float32')


class DataLoader(keras.utils.Sequence):
    def __init__(self, dataset: ImageDataset, batch_size: int = 1, shuffle: bool = True, **kwargs) -> None:
        super(DataLoader, self).__init__(**kwargs)
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.all_image_ids = self.dataset.image_ids.copy()

    def __len__(self) -> int:
        return math.ceil(len(self.all_image_ids) / self.batch_size)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        img_ids = self.all_image_ids[idx * self.batch_size: (idx + 1) * self.batch_size]
        return self.dataset.load_from_file(image_ids=img_ids, is_mask=False), self.dataset.load_from_file(image_ids=img_ids, is_mask=True)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            np.random.shuffle(self.all_image_ids)


class DataSet(keras.utils.Sequence):
    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int = 1, shuffle: bool = True, **kwargs) -> None:
        super(DataSet, self).__init__(**kwargs)
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return self.x.shape[0] // self.batch_size

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.x[idx * self.batch_size: (idx + 1) * self.batch_size], self.y[idx * self.batch_size: (idx + 1) * self.batch_size]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            xy = list(zip(self.x, self.y))
            random.shuffle(xy)
            self.x, self.y = zip(*xy)
            self.x = np.asarray(self.x, dtype='float32')
            self.y = np.asarray(self.y, dtype='float32')


class UNet:
    def __init__(self, root_dir: str, image_dir: str | Sequence[str], mask_dir: str | Sequence[str], allow_memory_growth: bool = True, use_gpus_no: Sequence[int] = (0, )) -> None:
        # Root directory of the project
        self.root_dir = os.path.join(root_dir, '3_UNet')

        # Directory to save logs and trained model
        self.model_dir = os.path.join(self.root_dir, "Models")

        # Path to training images and masks (single directories, or lists of directories, e.g., one per particle type)
        self.image_dir = image_dir
        self.mask_dir = mask_dir

        # Set up global variables
        self.use_dataloader = False
        self.contrast_optimization_range = (1, 99)
        self.prefix = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())

        # Hyper Parameters and Model Configuration
        self.batch_size = 1
        self.epochs = 100
        self.learning_rate = 0.001
        self.lr_decay = 'STEP_DECAY'  # LINEAR_DECAY, STEP_DECAY, or None
        self.weight_decay = 0.0  # Weight decay of the Adam optimizer (before v1.3.0, a float value for lr_decay was (mis)used for this)
        self.image_shape = (384, 384, 1)
        self.filters = 16

        # Infer number of output channels from mask shape
        tmp = np.array(Image.open(HelperFunctions.get_image_file_paths_from_directory(_as_list(self.mask_dir)[0])[0]))
        if len(tmp.shape) == 2 or tmp.shape[-1] == 1:
            self.output_channels = 1
        else:
            self.output_channels = tmp.shape[-1]

        # GPU configuration
        self.allow_memory_growth = allow_memory_growth
        self.use_gpus_no = use_gpus_no
        configure_gpus(allow_memory_growth, use_gpus_no)

        # Initialize Variables
        self.dataset_train = None
        self.dataset_val = None
        self.training_data = None
        self.validation_data = None
        self.model = None

    def load_images(self, subset: str) -> DataLoader | DataSet:
        assert subset in ['train', 'val']
        dataset = None

        if self.use_dataloader:
            if subset == "train":
                print('--- Using data generator during training ---')
                dataset = DataLoader(self.dataset_train, self.batch_size)
            elif subset == "val":
                dataset = DataLoader(self.dataset_val, self.batch_size)
        else:
            if subset == "train":
                print(f'Importing {len(self.dataset_train.image_ids)} augmented training images: {datetime.now()}')
                x = self.dataset_train.load_from_file(self.dataset_train.image_ids, is_mask=False)
                y = self.dataset_train.load_from_file(self.dataset_train.image_ids, is_mask=True)
                dataset = DataSet(x, y, self.batch_size)
                print(f'{x.shape[0]} augmented training images successfully imported: {datetime.now()}')
            elif subset == "val":
                print(f'Importing {len(self.dataset_val.image_ids)} augmented validation images: {datetime.now()}')
                x = self.dataset_val.load_from_file(self.dataset_val.image_ids, is_mask=False)
                y = self.dataset_val.load_from_file(self.dataset_val.image_ids, is_mask=True)
                dataset = DataSet(x, y, self.batch_size)
                print(f'{x.shape[0]} augmented training images successfully imported: {datetime.now()}')

        return dataset

    def step_decay(self, epoch: int, current_lr: float, drop: float = 0.5, epochs_drop: int = 10) -> float:
        if (epoch+1) % epochs_drop == 0:
            return current_lr * drop
        else:
            return current_lr

    def linear_decay(self, epoch: int, current_lr: float) -> float:
        power = 1  # 1 -> Linear Decay
        initial_lrate = self.learning_rate
        decay = (1 - (epoch / float(self.epochs))) ** power
        lrate = initial_lrate * decay
        return lrate

    def run_training(self) -> keras.Model:
        if not os.path.isdir(os.path.join(self.model_dir, self.prefix)):
            os.makedirs(os.path.join(self.model_dir, self.prefix))

        # Load the Training and Validation Datasets
        self.dataset_train = ImageDataset(self.image_dir, self.mask_dir, self.contrast_optimization_range, output_channels=self.output_channels)
        self.dataset_val = ImageDataset(self.image_dir, self.mask_dir, self.contrast_optimization_range, output_channels=self.output_channels)
        self.dataset_train.initialize_images('train')
        self.dataset_val.initialize_images('val')

        self.training_data = self.load_images('train')
        self.validation_data = self.load_images('val')

        self.model = self.create_model()

        # Callbacks
        checkpoint_path = os.path.join(self.model_dir, self.prefix, "Checkpoint_Lowest_Loss.keras")
        log_path = os.path.join(self.model_dir, self.prefix, 'training_log.csv')
        checkpoint = keras.callbacks.ModelCheckpoint(checkpoint_path, monitor='loss', verbose=1, save_best_only=True, mode='min')
        csv_logger = keras.callbacks.CSVLogger(log_path, separator=';', append=True)
        callbacks_list = [checkpoint, csv_logger]
        if self.lr_decay == 'STEP_DECAY':
            rate_scheduler = keras.callbacks.LearningRateScheduler(self.step_decay)
            callbacks_list.append(rate_scheduler)
        elif self.lr_decay == 'LINEAR_DECAY':
            rate_scheduler = keras.callbacks.LearningRateScheduler(self.linear_decay)
            callbacks_list.append(rate_scheduler)

        # Train the Model
        print('Start training the model: ' + str(datetime.now()))

        self.model.fit(self.training_data,
                       batch_size=self.batch_size,
                       epochs=self.epochs,
                       verbose=1,
                       callbacks=callbacks_list,
                       validation_data=self.validation_data,
                       )

        # Save the model
        print('Saving model to: ' + str(os.path.join(self.model_dir, self.prefix, 'model.keras')))
        self.model.save(os.path.join(self.model_dir, self.prefix, 'model.keras'))
        return self.model

    def run_inference(self, files: str, output_directory: str, model: str | keras.Model | None = None, tile_images: bool = False, threshold: float = -1, watershed_lines: bool = True, min_distance: int = 9, min_overlap: int = 2, manage_overlap_mode: int = 2, use_gpu: bool = False) -> None:
        # An explicitly specified model takes precedence; otherwise keep the current model (e.g., after run_training) or load the most recent one
        # (compile=False: the loss and metrics are not needed for inference)
        if isinstance(model, str):
            # Load the specified model
            self.model = keras.models.load_model(model, compile=False)
        elif model is not None:
            self.model = model
        elif self.model is None:
            # Load the most recent model
            self.model = keras.models.load_model(os.path.join(self.model_dir, sorted(os.listdir(self.model_dir))[-1], 'model.keras'), compile=False)

        input_files_all = HelperFunctions.load_and_preprocess_images(files, normalization_range=(0, 1), contrast_optimization_range=self.contrast_optimization_range, return_as_numpy=False)
        file_names = HelperFunctions.get_image_file_paths_from_directory(files)

        for j, inp in enumerate(tqdm(input_files_all)):
            input_files = np.array([inp])
            if not tile_images and tuple(input_files[0].shape[:2]) != tuple(self.image_shape[:2]):
                self.image_shape = input_files[0].shape
                input_img = keras.layers.Input(shape=(input_files.shape[1], input_files.shape[2], 1))
                multires_unet = UNet.multi_res_unet(input_img, output_channels=self.output_channels, conv_filters=self.filters)
                model_new = keras.models.Model(input_img, multires_unet)
                model_new.set_weights(self.model.get_weights())
                self.model = model_new

            if os.environ["KERAS_BACKEND"] == 'torch':
                if use_gpu:
                    device = torch.device('cuda')
                else:
                    device = torch.device('cpu')
                self.model.to(device)

            if use_gpu:
                device = 'gpu:0'
            else:
                device = 'cpu'

            with keras.device(device):
                for i in range(0, input_files.shape[0]):
                    input_file = input_files[i]
                    convert_to_probabilities = UNet.outputs_logits(self.model)
                    if tile_images:
                        tiles = np.array(HelperFunctions.tile_image(input_file, tile_size_w=self.image_shape[1], tile_size_h=self.image_shape[0], min_overlap=min_overlap))  # image_shape is (height, width)
                        prediction = np.array([keras.ops.convert_to_numpy(self.model(img.reshape(1, img.shape[0], img.shape[1], img.shape[2]), training=False))[0] for img in tiles])
                        if convert_to_probabilities:
                            prediction = UNet.logits_to_probabilities(prediction)
                        img = HelperFunctions.stitch_image(prediction, input_file.shape[1], input_file.shape[0], min_overlap=min_overlap, manage_overlap_mode=manage_overlap_mode)
                    else:
                        prediction = keras.ops.convert_to_numpy(self.model(input_file.reshape(1, input_file.shape[0], input_file.shape[1], input_file.shape[2]), training=False))
                        if convert_to_probabilities:
                            prediction = UNet.logits_to_probabilities(prediction)
                        img = prediction[0].copy()
                    img = img[:, :, 0]
                    Image.fromarray(img).save(os.path.join(output_directory, os.path.splitext(os.path.split(file_names[j])[-1])[0] + '_raw.tif'))
                    img = HelperFunctions.normalize_to_range(img, (0, 255)).astype(np.uint8)
                    img = HelperFunctions.segment(image=img, threshold=threshold, watershed_lines=watershed_lines, min_distance=min_distance, use_four_connectivity=True)
                    Image.fromarray(img).save(os.path.join(output_directory, os.path.split(file_names[j])[-1]))

    def create_model(self) -> keras.Model:
        if self.output_channels == 1:
            if self.use_dataloader:
                zeros = 0
                ones = 0
                tmp = None
                for index in range(0, len(self.dataset_train.image_ids)):
                    tmp = np.array(self.dataset_train.load_from_file(self.dataset_train.image_ids[index], is_mask=True))
                    zeros += np.count_nonzero(tmp == 0)
                    ones += np.count_nonzero(tmp)
                weighting = zeros / ones
                self.image_shape = tmp.shape[1:3]
            else:
                weighting = np.count_nonzero(self.training_data.y == 0) / np.count_nonzero(self.training_data.y)
                self.image_shape = self.training_data.y.shape[1:3]

            # Class weight balancing (computed from the logits, which is numerically more stable than from probabilities)
            loss_fn = WeightedBinaryCrossentropy(positive_weight=float(weighting), from_logits=True)
            metrics = [keras.metrics.MeanMetricWrapper(mae_from_logits, name='mae'), keras.metrics.BinaryAccuracy(threshold=0.0, name='acc')]  # logit > 0 <=> probability > 0.5
        else:
            if self.use_dataloader:
                tmp = None
                weights = np.zeros(self.output_channels)
                for index in range(0, len(self.dataset_train.image_ids)):
                    tmp = np.array(self.dataset_train.load_from_file(self.dataset_train.image_ids[index], is_mask=True))
                    weights += np.sum(tmp, axis=(0, 1, 2))
                weights /= np.sum(weights)
                self.image_shape = tmp.shape[1:3]
            else:
                weights = np.sum(self.training_data.y, axis=(0, 1, 2))
                weights /= np.sum(weights)
                self.image_shape = self.training_data.y.shape[1:3]

            loss_fn = keras.losses.CategoricalFocalCrossentropy(alpha=1/weights, gamma=2.0, from_logits=True)
            metrics = [keras.metrics.MeanMetricWrapper(mae_from_logits_softmax, name='mae'), keras.metrics.CategoricalAccuracy(name='acc')]  # argmax is the same for logits and probabilities

        input_layer = keras.layers.Input(shape=(self.image_shape[0], self.image_shape[1], 1))
        multires_unet = UNet.multi_res_unet(input_layer, output_channels=self.output_channels, conv_filters=self.filters)
        model = keras.models.Model(input_layer, multires_unet)

        opt = keras.optimizers.Adam(learning_rate=self.learning_rate, weight_decay=self.weight_decay if self.weight_decay > 0 else None)

        model.compile(loss=loss_fn, optimizer=opt, metrics=metrics)
        return model

    @staticmethod
    def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
        """Converts the network output (logits, channels last) to probabilities (sigmoid for a single channel, softmax otherwise)."""
        logits = np.asarray(logits, dtype='float32')
        if logits.shape[-1] == 1:
            return (1.0 / (1.0 + np.exp(-logits))).astype('float32')
        exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return (exp / np.sum(exp, axis=-1, keepdims=True)).astype('float32')

    @staticmethod
    def outputs_logits(model: keras.Model) -> bool:
        """Models created with v1.3.0 or later output logits, older models end with a sigmoid/softmax activation."""
        return not isinstance(model.layers[-1], keras.layers.Activation)

    ########################
    # Network Architecture #
    ########################
    @staticmethod
    def conv2d_bn(x: Tensor, filters: int, num_row: int, num_col: int, padding: str = 'same', strides: tuple[int, int] = (1, 1), activation: str | None = 'relu', name: str | None = None) -> Tensor:
        """
        2D Convolutional layers

        Arguments:
            x {keras layer} -- input layer
            filters {int} -- number of filters
            num_row {int} -- number of rows in filters
            num_col {int} -- number of columns in filters

        Keyword Arguments:
            padding {str} -- mode of padding (default: {'same'})
            strides {tuple} -- stride of convolution operation (default: {(1, 1)})
            activation {str} -- activation function (default: {'relu'})
            name {str} -- name of the layer (default: {None})

        Returns:
            [keras layer] -- [output layer]
        """
        x = keras.layers.Conv2D(filters, (num_row, num_col), strides=strides, padding=padding, use_bias=False)(x)
        x = keras.layers.BatchNormalization(axis=3, scale=False)(x)
        if activation is None:
            return x
        x = keras.layers.Activation(activation, name=name)(x)
        return x

    @staticmethod
    def trans_conv2d_bn(x: Tensor, filters: int, num_row: int, num_col: int, padding: str = 'same', strides: tuple[int, int] = (2, 2), name: str | None = None) -> Tensor:
        """
        2D Transposed Convolutional layers

        Arguments:
            x {keras layer} -- input layer
            filters {int} -- number of filters
            num_row {int} -- number of rows in filters
            num_col {int} -- number of columns in filters

        Keyword Arguments:
            padding {str} -- mode of padding (default: {'same'})
            strides {tuple} -- stride of convolution operation (default: {(2, 2)})
            name {str} -- name of the layer (default: {None})

        Returns:
            [keras layer] -- [output layer]
        """
        x = keras.layers.Conv2DTranspose(filters, (num_row, num_col), strides=strides, padding=padding)(x)
        x = keras.layers.BatchNormalization(axis=3, scale=False)(x)
        return x

    @staticmethod
    def multi_res_block(u: int, inp: Tensor, alpha: float = 1.67) -> Tensor:
        """
        MultiRes Block

        Arguments:
            U {int} -- Number of filters in a corrsponding UNet stage
            inp {keras layer} -- input layer

        Returns:
            [keras layer] -- [output layer]
        """
        w = alpha * u
        shortcut = inp
        shortcut = UNet.conv2d_bn(shortcut, int(w*0.167) + int(w*0.333) + int(w*0.5), 1, 1, activation=None, padding='same')
        conv3x3 = UNet.conv2d_bn(inp, int(w*0.167), 3, 3, activation='relu', padding='same')
        conv5x5 = UNet.conv2d_bn(conv3x3, int(w*0.333), 3, 3, activation='relu', padding='same')
        conv7x7 = UNet.conv2d_bn(conv5x5, int(w*0.5), 3, 3, activation='relu', padding='same')
        out = keras.layers.concatenate([conv3x3, conv5x5, conv7x7], axis=3)
        out = keras.layers.BatchNormalization(axis=3)(out)
        out = keras.layers.add([shortcut, out])
        out = keras.layers.Activation('relu')(out)
        out = keras.layers.BatchNormalization(axis=3)(out)
        return out

    @staticmethod
    def res_path(filters: int, length: int, inp: Tensor) -> Tensor:
        """
        ResPath

        Arguments:
            filters {int} -- [description]
            length {int} -- length of ResPath
            inp {keras layer} -- input layer

        Returns:
            [keras layer] -- [output layer]
        """
        shortcut = inp
        shortcut = UNet.conv2d_bn(shortcut, filters, 1, 1, activation=None, padding='same')
        out = UNet.conv2d_bn(inp, filters, 3, 3, activation='relu', padding='same')
        out = keras.layers.add([shortcut, out])
        out = keras.layers.Activation('relu')(out)
        out = keras.layers.BatchNormalization(axis=3)(out)

        for i in range(length-1):
            shortcut = out
            shortcut = UNet.conv2d_bn(shortcut, filters, 1, 1, activation=None, padding='same')
            out = UNet.conv2d_bn(out, filters, 3, 3, activation='relu', padding='same')
            out = keras.layers.add([shortcut, out])
            out = keras.layers.Activation('relu')(out)
            out = keras.layers.BatchNormalization(axis=3)(out)
        return out

    @staticmethod
    def multi_res_unet(inputs: Tensor, output_channels: int = 1, conv_filters: int = 16) -> Tensor:
        """
        MultiResUNet

        Arguments:
            inputs {keras.layers.Input} -- Input Layer
            output_channels {int} -- number of channels in the output
            conv_filters {int} -- number of convolutional filters

        Returns:
            [keras model] -- MultiResUNet model
        """
        filters = conv_filters
        # Make sure the input has a size that can be downsampled at least 4 times (if not, use reflection padding)
        padding_height = ((2 ** 4 - inputs.shape[1] % 2 ** 4) % 2 ** 4)
        padding_width = ((2 ** 4 - inputs.shape[2] % 2 ** 4) % 2 ** 4)
        inputs_padded = ReflectionPadding2D((padding_width, padding_height))(inputs)

        mresblock1 = UNet.multi_res_block(filters, inputs_padded)
        pool1 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock1)
        mresblock1 = UNet.res_path(filters, 4, mresblock1)

        mresblock2 = UNet.multi_res_block(filters * 2, pool1)
        pool2 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock2)
        mresblock2 = UNet.res_path(filters * 2, 3, mresblock2)

        mresblock3 = UNet.multi_res_block(filters * 4, pool2)
        pool3 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock3)
        mresblock3 = UNet.res_path(filters * 4, 2, mresblock3)

        mresblock4 = UNet.multi_res_block(filters * 8, pool3)
        pool4 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock4)
        mresblock4 = UNet.res_path(filters * 8, 1, mresblock4)

        mresblock5 = UNet.multi_res_block(filters * 16, pool4)

        # NB: Before v1.3.0, the decoder blocks used a hard-coded base of 32 filters (as in the original MultiResUNet implementation) instead of conv_filters
        up6 = keras.layers.concatenate([keras.layers.Conv2DTranspose(filters*8, (2, 2), strides=(2, 2), padding='same')(mresblock5), mresblock4], axis=3)
        mresblock6 = UNet.multi_res_block(filters * 8, up6)

        up7 = keras.layers.concatenate([keras.layers.Conv2DTranspose(filters*4, (2, 2), strides=(2, 2), padding='same')(mresblock6), mresblock3], axis=3)
        mresblock7 = UNet.multi_res_block(filters * 4, up7)

        up8 = keras.layers.concatenate([keras.layers.Conv2DTranspose(filters*2, (2, 2), strides=(2, 2), padding='same')(mresblock7), mresblock2], axis=3)
        mresblock8 = UNet.multi_res_block(filters * 2, up8)

        up9 = keras.layers.concatenate([keras.layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding='same')(mresblock8), mresblock1], axis=3)
        mresblock9 = UNet.multi_res_block(filters, up9)

        cropped = keras.layers.Cropping2D(cropping=((padding_height // 2, padding_height // 2 + padding_height % 2), (padding_width // 2, padding_width // 2 + padding_width % 2)))(mresblock9)

        # The network outputs raw logits (no sigmoid/softmax) - the losses are computed from the logits, which is numerically more stable (no clipping of probabilities).
        # Use UNet.logits_to_probabilities to convert the output to probabilities.
        if output_channels == 1:
            conv10 = UNet.conv2d_bn(cropped, 1, 1, 1, activation=None)
        else:
            conv10 = keras.layers.Conv2D(output_channels, (1, 1), strides=1, activation=None)(cropped)
        conv10 = keras.layers.Identity(name='output_logits')(conv10)

        return conv10


@keras.saving.register_keras_serializable()
class ReflectionPadding2D(keras.layers.Layer):
    """Implements Reflection Padding as a layer.
    Args:
        padding(tuple): Total amount of padding for the spatial dimensions (will be split between left/right and up/down).
    Returns:
        A padded tensor with the same type as the input tensor.
    """

    def __init__(self, padding: tuple[int, int] = (2, 2), **kwargs) -> None:
        self.padding = tuple(padding)
        super(ReflectionPadding2D, self).__init__(**kwargs)

    def call(self, input_tensor: Tensor, mask: Tensor | None = None) -> Tensor:
        padding_width, padding_height = self.padding
        if padding_width == 0 and padding_height == 0:
            return input_tensor

        padding_tensor = (
            (0, 0),
            (padding_height // 2, padding_height // 2 + padding_height % 2),
            (padding_width // 2, padding_width // 2 + padding_width % 2),
            (0, 0),
        )
        return keras.ops.pad(input_tensor, padding_tensor, mode="reflect")

    # def compute_output_shape(self, input_shape):
    #     return input_shape[0], input_shape[1] + self.padding[0], input_shape[2] + self.padding[1], input_shape[3]


if __name__ == '__main__':
    unet = UNet(root_dir='./', image_dir='images', mask_dir='masks')
