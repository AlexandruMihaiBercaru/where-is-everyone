import cv2 as cv
import numpy as np
import ntpath
import glob
import pdb
from parameters import *


def show_image(name, image):
    scale_factor = 1
    image = cv.resize(image, (0, 0), fx=scale_factor, fy=scale_factor)
    cv.imshow(name, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def show_detections_without_ground_truth(detections, scores, file_names, params: Parameters):
    """
    detections, scores, file_names: numpy arrays de dimensiune N (N - numarul total de detectii)
    detections.shape = (N,4)
    """
    test_images_path = os.path.join(params.dir_test_examples, '*.jpg')
    test_files = glob.glob(test_images_path)

    for test_file in test_files:
        image = cv.imread(test_file)
        short_file_name = ntpath.basename(test_file)

        indices_detection_current_image = np.where(file_names == short_file_name)
        current_detections = detections[indices_detection_current_image]
        current_scores = scores[indices_detection_current_image]

        for idx, detection in enumerate(current_detections):
            cv.rectangle(image, (detection[0], detection[1]), (detection[2], detection[3]), (0, 0, 255), thickness=2)
            cv.putText(image, "score: " + str(current_scores[idx])[:4],
                       (detection[0], detection[1]), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if params.character is None:
            cv.imwrite(os.path.join(params.dir_save_files, "detections_" + short_file_name), image)
        else:
            cv.imwrite(os.path.join(params.dir_save_files, f"detections_{params.character}_{short_file_name}"), image)
        # show_image('Image', image)


def show_detections_with_ground_truth(detections, scores, file_names, params:Parameters):
    if params.character is None:
        ground_truth_bboxes = np.loadtxt(params.path_annotations, dtype='str')
    else:
        ground_truth_bboxes = np.loadtxt(params.character_annotations, dtype='str')

    test_images_path = os.path.join(params.dir_test_examples, '*.jpg')
    test_files = glob.glob(test_images_path)

    for test_file in test_files:
        image = cv.imread(test_file)
        short_file_name = ntpath.basename(test_file)

        indices_detection_current_image = np.where(file_names == short_file_name)
        current_detections = detections[indices_detection_current_image]
        current_scores = scores[indices_detection_current_image]

        for idx, detection in enumerate(current_detections):
            cv.rectangle(image, (detection[0], detection[1]), (detection[2], detection[3]), (0, 0, 255), thickness=2)
            cv.putText(image, "score: " + str(current_scores[idx])[:4],
                       (detection[0], detection[1]), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        annotations = ground_truth_bboxes[ground_truth_bboxes[:, 0] == short_file_name]
        for detection in annotations:
            cv.rectangle(image, (int(detection[1]), int(detection[2])), (int(detection[3]), int(detection[4])), (0, 255, 0), thickness = 2)

        if params.character is None:
            cv.imwrite(os.path.join(params.dir_save_files, "detections_" + short_file_name), image)
        else:
            cv.imwrite(os.path.join(params.dir_save_files, f"detections_{params.character}_{short_file_name}"), image)
        # show_image('Image', image)

