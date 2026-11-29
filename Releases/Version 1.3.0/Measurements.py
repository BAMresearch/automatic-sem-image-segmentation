from __future__ import annotations

import math

import numpy as np
import cv2

from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage
from scipy.spatial.distance import cdist


def eight_to_four_connected(img: np.ndarray) -> np.ndarray:
    """Removes pixels so that foreground regions that only touch diagonally (8-connected) are no longer connected (i.e., they are separated in 4-connectivity).

    The image is modified in place (and returned). For every 2x2 window (in raster order), if the two foreground pixels lie on a diagonal and the other two
    pixels are background, one of the foreground pixels is set to 0.
    The windows of one row are processed at once: a window at column y only modifies pixel (x, y) or (x+1, y), which are not part of the window at column y+1,
    so the result is identical to processing the windows one by one (rows still have to be processed in order).
    """
    if np.count_nonzero(img) > 2 and np.count_nonzero(img) < img.size - 2:  # If there are less than two 0 or 1 entries in the entire image just use the image as is
        for x in range(0, img.shape[0] - 1):
            top_left = img[x, :-1] != 0
            top_right = img[x, 1:] != 0
            bottom_left = img[x + 1, :-1] != 0
            bottom_right = img[x + 1, 1:] != 0
            anti_diagonal = ~top_left & ~bottom_right & bottom_left & top_right  # Foreground only at (x+1, y) and (x, y+1) -> remove (x+1, y)
            main_diagonal = ~anti_diagonal & ~bottom_left & ~top_right & top_left & bottom_right  # Foreground only at (x, y) and (x+1, y+1) -> remove (x, y)
            img[x + 1, :-1][anti_diagonal] = 0
            img[x, :-1][main_diagonal] = 0
    return img


class Measure(object):
    """
    Helper class for obtaining different measurements of objects in an image.
    Requires numpy, cv2, scipy and scikit-image.
    For installation, run:
    pip install numpy
    pip install opencv-python
    pip install scipy
    pip install scikit-image
    """

    def __init__(self, img: np.ndarray, pixelDistance: float = 1.0, knownDistance: float = 1.0, unit: str = 'pixels', threshold: float = -1.0, darkBackground: bool = False,
                 applyWatershed: bool = True, excludeEdges: bool = True, grayscaleImage: np.ndarray | None = None) -> None:
        """
        :param img: Image (as numpy array)
        :param pixelDistance: For calibration: Known distance of an object in pixels
        :param knownDistance: For calibration: Known distance of an object in real units
        :param unit: For calibration: Unit used in the calibration
        :param threshold: If the image is not a black/white image, use this value for the threshold (-1 means Otsu)
        :param darkBackground: Is the background dark or bright (only relevant if the image is thresholded)
        :param excludeEdges: Exclude particles touching the edges of the image
        :param grayscaleImage: The grayscale image (only relevant if img is a mask of a corresponding grayscale image
                               and mean intensities under the mask are needed)
        """
        # If not a grayscale image, convert to grayscale and apply
        # threshold and watershed (needed by cv2.findContours())
        if len(img.shape) != 2:
            img = cv2.cvtColor(src=img.copy(), code=cv2.COLOR_BGR2GRAY).copy()
        if np.any((img > 1) & (img < 255)) or np.all((img >= 0) & (img <= 1)):
            self.image = Measure.segment(img, threshold=threshold, darkBackground=darkBackground,
                                      applyWatershed=applyWatershed)
        else:
            self.image = np.asarray(img.copy(), dtype='uint8')

        if not (grayscaleImage is None):
            if len(grayscaleImage.shape) != 2:
                self.gsImage = cv2.cvtColor(src=grayscaleImage.copy(), code=cv2.COLOR_BGR2GRAY).copy()
            else:
                self.gsImage = np.asarray(grayscaleImage.copy())

        self._allContours = None
        self.areas = None
        self.completenessScores = None
        self.contours = None
        self.contourHierarchy = None
        self.convexHulls = None
        self.convexnessScores = None
        self.maxFeretDiameters = None
        self.maxFeretPoints = None
        self.minFeretDiameters = None
        self.minFeretPoints = None
        self.number = None
        self.perimeters = None
        self.meanIntensities = None
        self.minAreaRects = None
        self.minFeretRects = None

        self.pixelDistance = pixelDistance
        self.knownDistance = knownDistance
        self.unit = unit
        self.excludeEdges = excludeEdges

        # Get the contours because they are needed for all further calculations
        self.__calculateContours()

    def __calculateContours(self) -> None:
        """
        Wrapper method for cv2.findContours
        Is executed in the constructor during initialization, and sets the class variables
        contours and contourHierarchy on which all further measurements depend.
        """
        # RETR_LIST returns exactly the same contours as RETR_TREE (only possibly in a different order), but without building the nesting hierarchy, which
        # scales superlinearly with the number of contours in opencv (e.g., ~45 s vs. ~1 s for a noisy 4096x3072 mask with ~640k contours)
        self._allContours, self.contourHierarchy = cv2.findContours(image=self.image, mode=cv2.RETR_LIST,
                                                                    method=cv2.CHAIN_APPROX_SIMPLE)

        # NB: contourHierarchy refers to the indices in _allContours (it is not updated when contours are removed below, it does not contain parent/child
        # relations since RETR_LIST is used, and it is None for empty images)
        self._allContours = list(self._allContours)

        # Build the filtered list in a single pass (deleting the removed contours one by one from the list scales quadratically with the number of contours)
        self.contours = []
        x_max = self.image.shape[1] - 1
        y_max = self.image.shape[0] - 1
        for c in self._allContours:
            # Small contours (the vast majority in noisy masks) are handled with plain python numbers, which is much faster than numpy for a few points
            points = c[:, 0, :].tolist() if len(c) < 5 else None
            # If a contour touches the edge of the image, remove it from the list
            if points is not None:
                touches_edge = any(x >= x_max or y >= y_max or x == 0 or y == 0 for x, y in points)
            else:
                touches_edge = bool(np.any(c[:, 0, 0] >= x_max) or np.any(c[:, 0, 1] >= y_max) or np.any(c == 0))
            if touches_edge:
                if self.excludeEdges:
                    continue
            # If a contour consists of less than 5 points and is very short, remove it from the list
            elif points is not None:
                # If the (closed) perimeter is less than 2 pixels, omit
                if cv2.arcLength(c, True) < 8:
                    continue
            self.contours.append(c)
        self.number = len(self.contours)

    def __removeShapeMeasurements(self, shapeIndex: int) -> None:
        """
        Remove all values associated with the shape of the specified index
        :param: shapeIndex: Index of the shape for which the values should be deleted
        """
        if self.areas is not None:
            del self.areas[shapeIndex]
        if self.completenessScores is not None:
            del self.completenessScores[shapeIndex]
        if self.convexnessScores is not None:
            del self.convexnessScores[shapeIndex]
        if self.contours is not None:
            del self.contours[shapeIndex]
        if self.convexHulls is not None:
            del self.convexHulls[shapeIndex]
        if self.maxFeretDiameters is not None:
            del self.maxFeretDiameters[shapeIndex]
        if self.maxFeretPoints is not None:
            del self.maxFeretPoints[shapeIndex]
        if self.minFeretDiameters is not None:
            del self.minFeretDiameters[shapeIndex]
        if self.minFeretPoints is not None:
            del self.minFeretPoints[shapeIndex]
        if self.perimeters is not None:
            del self.perimeters[shapeIndex]
        if self.meanIntensities is not None:
            del self.meanIntensities[shapeIndex]
        if self.minAreaRects is not None:
            del self.minAreaRects[shapeIndex]
        if self.minFeretRects is not None:
            del self.minFeretRects[shapeIndex]

    @staticmethod
    def segment(image: np.ndarray, threshold: float = -1.0, applyWatershed: bool = True, min_distance: int = 9, darkBackground: bool = False) -> np.ndarray:
        """
        Segments a grayscale image based on threshold and watershed.
        :param image: Image that is segmented
        :param threshold: Threshold value (if < 0, Otsu threshold is applied)
        :param applyWatershed: Whether to apply Watershed after thresholding
        :param min_distance: Minimum distance that will be split by watershed lines (increase if oversegmentation occurs)
        :param darkBackground: If True, values > threshold are set to 255, if False, values < Threshold are set to 255.
        :return: Segmented image as numpy array of dtype=uint8, values are 0 and 255.
        """
        img = image.copy()

        if threshold < 0:
            threshold = threshold_otsu(img)
        if darkBackground:
            mask = img > threshold
        else:
            mask = img < threshold

        if not applyWatershed or np.min(mask) == np.max(mask):
            return np.asarray(mask * 255, dtype='uint8')

        # Get the Euclidian Distance Map and smooth it
        distance = ndimage.distance_transform_edt(mask)
        distance = ndimage.gaussian_filter(distance, sigma=1)

        # Get the local maxima of the distance map as an image
        local_max = peak_local_max(distance, min_distance=min_distance)
        local_maxi = np.zeros_like(img, dtype='uint8')
        local_maxi[tuple(local_max.T)] = 1

        # Merge maxima that are close by
        # local_maxi = ndimage.binary_dilation(local_maxi, iterations=2)
        # Contract the maxima back into a single point
        # local_maxi = ndimage.binary_erosion(local_maxi, iterations=2)

        markers = ndimage.label(local_maxi)[0]
        labels = watershed(-distance, markers, connectivity=np.ones((3, 3)), mask=mask, watershed_line=applyWatershed)
        # labels = watershed(-distance, watershed_line=True)
        # labels = np.logical_and(labels, mask)

        return np.asarray((labels > 0) * 255, dtype='uint8')

    def calculateAreas(self) -> list[float]:
        """
        Calculates the areas of all shapes in the class variable contours (taking calibration into account),
         adds them to a list stored in the class variable areas, and also returns the list.
        :return: List of areas of the particles (taking calibration into account)
        """
        self.areas = [cv2.contourArea(c) * (self.knownDistance ** 2) / (self.pixelDistance ** 2) for c in self.contours]
        return self.areas

    def calculateMeanIntensities(self) -> list[float]:
        """
        Calculates the mean intensity of all shapes in the class variable contours (taking calibration into account),
        adds them to a list stored in the class variable mean intensities, and also returns the list.
        :return: List of mean intensities of the particles (taking calibration into account)
        """
        self.meanIntensities = []
        for i in range(0, self.number):
            # Rasterize the filled contour (including its boundary) inside its bounding box and average the grayscale values under it
            x0, y0, w, h = cv2.boundingRect(self.contours[i])
            inside = np.zeros((h, w), dtype='uint8')
            cv2.drawContours(inside, [self.contours[i]], 0, color=1, thickness=-1, offset=(-x0, -y0))  # Pass only this contour (passing all contours makes this O(n^2))
            mean = cv2.mean(np.asarray(self.gsImage[y0:y0 + h, x0:x0 + w], dtype='float64'), mask=inside)[0]
            if mean > 0:
                self.meanIntensities.append(mean / ((self.knownDistance ** 2) / (self.pixelDistance ** 2)))
            else:
                self.meanIntensities.append(0.0)
        return self.meanIntensities

    def calculatePerimeters(self) -> list[float]:
        """
        Calculates the perimeters of all shapes in the class variable contours (taking calibration into account),
        adds them to a list stored in the class variable perimeters, and also returns the list.
        :return: List of perimeters of the particles (taking calibration into account)
        """
        self.perimeters = [cv2.arcLength(c, True) * self.knownDistance / self.pixelDistance for c in self.contours]
        return self.perimeters

    def calculateConvexHulls(self) -> list[list[np.ndarray]]:
        """
        Calculates the convex hulls of all shapes and stores them in the class variable convexHulls (formatted in a way so that they can easily be drawn
        with cv2.drawContours(), i.e., a list with one entry [hull] per shape, where hull is an array of shape (n, 1, 2)). It also returns the list.
        :return: List of convex hull points
        """
        self.convexHulls = [[cv2.convexHull(c)] for c in self.contours]
        return self.convexHulls

    @staticmethod
    def _minFeret(hull: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Minimum Feret diameter (minimum caliper width) of a convex polygon, i.e., the minimum over all hull edges of the maximum distance of a hull vertex
        from the line through that edge (one of the calipers always lies on a hull edge, see https://blogs.mathworks.com/steve/2018/02/20/minimum-feret-diameter/).
        :param hull: Convex hull vertices, array of shape (n, 2)
        :return: Minimum Feret diameter (in pixels), and the two points defining it (foot of the perpendicular on the edge, and the opposite vertex)
        """
        hull = np.asarray(hull, dtype='float64')
        if len(hull) < 3:  # Point or line: no width
            return 0.0, np.asarray([hull[0], hull[0]])
        edge_start = hull
        edge_vector = np.roll(hull, -1, axis=0) - hull
        edge_length = np.hypot(edge_vector[:, 0], edge_vector[:, 1])
        valid = edge_length > 0
        edge_start, edge_vector, edge_length = edge_start[valid], edge_vector[valid], edge_length[valid]
        # Distance of every vertex (columns) from the line through every edge (rows), via the cross product
        relative = hull[None, :, :] - edge_start[:, None, :]
        distances = np.abs(edge_vector[:, None, 0] * relative[:, :, 1] - edge_vector[:, None, 1] * relative[:, :, 0]) / edge_length[:, None]
        farthest_vertex = np.argmax(distances, axis=1)
        widths = distances[np.arange(len(distances)), farthest_vertex]
        edge = int(np.argmin(widths))
        p1 = hull[farthest_vertex[edge]]
        p0 = edge_start[edge] + np.dot(p1 - edge_start[edge], edge_vector[edge]) / edge_length[edge] ** 2 * edge_vector[edge]
        return float(widths[edge]), np.asarray([p0, p1])

    def calculateMinFeretDiameters(self) -> tuple[list[float], list[np.ndarray]]:
        """
        Calculate the minimum Feret Diameters (taking calibration into account) and the corresponding points and store
        them as a list in the class variables minFeretDiameters and minFeretPoints. The points are stored in a way so
        that they can easily be drawn with the cv2.drawContours() method. It also returns both lists.
        :return: List of minimum Feret Diameters and the coordinates of the corresponding points
        """
        if self.convexHulls is None:
            self.calculateConvexHulls()
        self.minFeretDiameters = []
        self.minFeretPoints = []
        for i in range(0, self.number):
            width, points = Measure._minFeret(self.convexHulls[i][0][:, 0, :])
            self.minFeretDiameters.append(width * self.knownDistance / self.pixelDistance)
            self.minFeretPoints.append(points)
        return self.minFeretDiameters, self.minFeretPoints

    def calculateMaxFeretDiameters(self) -> tuple[list[float], list[np.ndarray]]:
        """
        Calculate the maximum Feret Diameters (taking calibration into account) and the corresponding points and store
        them as a list in the class variables maxFeretDiameters and maxFeretPoints. The points are stored in a way so
        that they can easily be drawn with the cv2.drawContours() method. It also returns both lists.
        The maximum Feret diameter is the largest distance between two vertices of the convex hull.
        :return: List of maximum Feret Diameters and the coordinates of the corresponding points
        """
        if self.convexHulls is None:
            self.calculateConvexHulls()
        self.maxFeretDiameters = []
        self.maxFeretPoints = []
        for i in range(0, self.number):
            hull = self.convexHulls[i][0][:, 0, :]
            distances = cdist(hull, hull)
            p, q = np.unravel_index(np.argmax(distances), distances.shape)
            self.maxFeretDiameters.append(distances[p, q] * self.knownDistance / self.pixelDistance)
            self.maxFeretPoints.append(np.asarray([hull[p], hull[q]]))
        return self.maxFeretDiameters, self.maxFeretPoints

    def calculateConvexnessScores(self, dim: int = 2) -> list[float]:
        """
        Calculates the convexness score of the shapes in the contours array, stores them in the class variable
        convexnessScore, and also returns the list. If the dimensionality is set to 1, this is the ratio of the
        convex hull of the shape to its perimeter, if it is set to 2 it is the ratio of the area of the shape to
        the area of its convex hull. Either way, a value close to 1 means that the shape is more convex.
        :param dim: Dimensionality used for calculating the convexness (has to be 1 or 2)
        :return: List of convexness scores of the shapes
        """
        assert dim in [1, 2]
        if self.convexHulls is None:
            self.calculateConvexHulls()

        self.convexnessScores = []

        for i in range(0, self.number):
            if dim == 1:
                perimHull = cv2.arcLength(self.convexHulls[i][0], True)
                if self.perimeters is None:
                    self.calculatePerimeters()
                self.convexnessScores.append(perimHull * self.knownDistance / self.pixelDistance / self.perimeters[i])
            else:
                areaHull = cv2.contourArea(self.convexHulls[i][0])
                if self.areas is None:
                    self.calculateAreas()
                if areaHull is None or areaHull == 0 or np.isnan(areaHull):
                    # Usually occurs when there are only two points in the convex hull and hence areaHull==0
                    self.convexnessScores.append(1.0)
                else:
                    self.convexnessScores.append(
                        self.areas[i] / (areaHull * (self.knownDistance / self.pixelDistance) ** 2))

        return self.convexnessScores

    def calculateCompletenessScores(self) -> list[float]:
        """
        Calculates the completeness score of the shapes in the contours array, stores them in the class variable
        completenessScores, and also returns the list. The completeness score is defined as the ratio of the area
        of the particle to the area of an ellipse fitted to the particle.
        :return: List of completeness scores
        """
        self.completenessScores = []
        if self.areas is None:
            self.calculateAreas()

        for i in range(0, len(self.contours)):
            if len(self.contours[i]) < 5:
                # Must have at least 5 points to fit an ellipse.
                # If there are less, take the number of pixels as the area of the ellipse
                self.completenessScores.append(self.areas[i] / len(self.contours[i]))
            else:
                # Fit an Ellipse to the contour. Omit (x, y) coordinates because we don't need them here
                (__, (MA, ma), angle) = cv2.fitEllipse(self.contours[i])
                if MA is None or ma is None or np.isnan(MA) or np.isnan(ma) or MA == 0 or ma == 0:
                    self.completenessScores.append(2)
                else:
                    self.completenessScores.append(self.areas[i] /
                                                   (np.pi * MA / 2.0 * ma / 2.0 * (
                                                           self.knownDistance / self.pixelDistance) ** 2))
        return self.completenessScores

    def calculateMinAreaRects(self) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
        """
        Calculates the (non-axis-aligned) bounding box of all shapes in the class variable contours (taking calibration
        into account for sizes but NOT for pixel coordinates), adds them to a list stored in the class variable
        minAreaRects, and also returns the list.
        :return: List of non-axis-aligned bounding boxes of the particles (center of mass, shape, angle)
        """
        self.minAreaRects = [cv2.minAreaRect(c) for c in self.contours]
        for i in range(0, len(self.minAreaRects)):  # Use calibration for rectangle width and height
            self.minAreaRects[i] = (self.minAreaRects[i][0], (
                self.minAreaRects[i][1][0] * self.knownDistance / self.pixelDistance,
                self.minAreaRects[i][1][1] * self.knownDistance / self.pixelDistance), self.minAreaRects[i][2])
        return self.minAreaRects

    def calculateMinFeretRects(self) -> list[tuple[tuple[int, int], tuple[float, float], float]]:
        """
        Calculates the rectengular bounding box given by the Minimum Feret Diameter and a line perpendicular to it for all shapes in the class variable contours (taking calibration
        into account for sizes but NOT for pixel coordinates), adds them to a list stored in the class variable
        minFeretRects, and also returns the list.
        :return: List of bounding boxes of the particles (center of mass, shape, angle)
        """
        self.minFeretRects = []
        if self.minFeretDiameters is None:
            self.calculateMinFeretDiameters()

        for i, c in enumerate(self.convexHulls):
            c = np.asarray(c[0])
            p0, p1 = self.minFeretPoints[i]
            length = math.dist(p0, p1)
            angle = np.rad2deg(np.arccos((p1[0] - p0[0]) / length)) if length > 0 else 0.0  # Angle of Min Feret and x-axis in Degrees
            if p1[1] < p0[1]:
                angle = -angle
            moments = cv2.moments(c)
            if moments['m00'] != 0:
                c_center = (int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00']))
            else:  # Degenerate hull (point or line)
                c_center = tuple(int(v) for v in np.mean(c[:, 0, :], axis=0))
            # Rotate the hull around its center by -angle, so that the Min Feret is aligned with the x-axis (positive angles in cv2.getRotationMatrix2D
            # rotate counter-clockwise in image coordinates, i.e., by -angle in the coordinate system used here)
            c_rotated = cv2.transform(c.astype('float32'), cv2.getRotationMatrix2D(c_center, float(angle), 1.0))
            width = (np.max(c_rotated[:, :, 0]) - np.min(c_rotated[:, :, 0])) * self.knownDistance / self.pixelDistance
            height = (np.max(c_rotated[:, :, 1]) - np.min(c_rotated[:, :, 1])) * self.knownDistance / self.pixelDistance
            self.minFeretRects.append((c_center, (width, height), angle))

        return self.minFeretRects

    def filterResults(self, filterType: str, minValue: float = 0.0, maxValue: float = -1.0) -> None:
        """
        Filter the results based on area, completeness score, convexness score, mean intensity,
        maxFeretDianmeter, minFeretDiameter, perimeter
        :param filterType: Quantity based on which the results are filtered
        :param minValue: Minimum value of that quantity that should still be included
        :param maxValue: Maximum value of that quantity that should still be included
        """
        assert filterType in {'area', 'completenessScore', 'convexnessScore', 'meanIntensity', 'maxFeretDiameter',
                              'minFeretDiameter', 'perimeter', 'minAreaRects', 'minFeretRects'}

        if minValue == 0 and maxValue < minValue:
            return

        if filterType == 'area':
            if self.areas is None:
                self.calculateAreas()
            for i in range(self.number - 1, -1, -1):
                if self.areas[i] < minValue or (self.areas[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'completenessScore':
            if self.completenessScores is None:
                self.calculateCompletenessScores()
            for i in range(self.number - 1, -1, -1):
                if self.completenessScores[i] < minValue or (
                        self.completenessScores[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'convexnessScore':
            if self.convexnessScores is None:
                self.calculateConvexnessScores()
            for i in range(self.number - 1, -1, -1):
                if self.convexnessScores[i] < minValue or (
                        self.convexnessScores[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'meanIntensity':
            if self.meanIntensities is None:
                self.calculateMeanIntensities()
            for i in range(self.number - 1, -1, -1):
                if self.meanIntensities[i] < minValue or (self.meanIntensities[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'maxFeretDiameter':
            if self.maxFeretDiameters is None:
                self.calculateMaxFeretDiameters()
            for i in range(self.number - 1, -1, -1):
                if self.maxFeretDiameters[i] < minValue or (
                        self.maxFeretDiameters[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'minFeretDiameter':
            if self.minFeretDiameters is None:
                self.calculateMinFeretDiameters()
            for i in range(self.number - 1, -1, -1):
                if self.minFeretDiameters[i] < minValue or (
                        self.minFeretDiameters[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'perimeter':
            if self.perimeters is None:
                self.calculatePerimeters()
            for i in range(self.number - 1, -1, -1):
                if self.perimeters[i] < minValue or (self.perimeters[i] > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'minAreaRects':
            if self.minAreaRects is None:
                self.calculateMinAreaRects()
            for i in range(self.number - 1, -1, -1):
                if max(self.minAreaRects[i][1][0], self.minAreaRects[i][1][1]) < minValue or (
                        min(self.minAreaRects[i][1][0],
                            self.minAreaRects[i][1][1]) > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        elif filterType == 'minFeretRects':
            if self.minFeretRects is None:
                self.calculateMinFeretRects()
            for i in range(self.number - 1, -1, -1):
                if max(self.minFeretRects[i][1][0], self.minFeretRects[i][1][1]) < minValue or (
                        min(self.minFeretRects[i][1][0],
                            self.minFeretRects[i][1][1]) > maxValue and maxValue >= minValue):
                    self.__removeShapeMeasurements(i)

        self.number = len(self.contours)
