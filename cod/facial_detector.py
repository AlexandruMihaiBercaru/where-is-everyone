from parameters import *
import numpy as np
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import glob
import cv2 as cv
import pickle
import ntpath
from copy import deepcopy
import timeit
from skimage.feature import hog
from utils import intersection_over_union, image_pyramid
import random


class FacialDetector:
    def __init__(self, params: Parameters):
        self.params = params
        self.best_model = None

    def get_positive_descriptors(self):
        images_path = os.path.join(self.params.dir_pos_examples, "*.jpg")
        files = glob.glob(images_path)

        num_images = len(files)
        positive_descriptors = []
        print(f'Calculam descriptorii pentru {num_images} exemple pozitive...')
        for idx in range(num_images):
            print(f'Procesam exemplul pozitiv {idx}')

            img = cv.imread(files[idx], cv.IMREAD_GRAYSCALE)

            # redimensionez imaginea
            resized_img = cv.resize(img, (self.params.dim_window_x, self.params.dim_window_y), interpolation=cv.INTER_CUBIC)
            features = hog(resized_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                           cells_per_block=(2, 2), feature_vector=True)
            positive_descriptors.append(features)

            if self.params.image_rotations > 0:

                features = hog(np.fliplr(resized_img),
                               pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                               cells_per_block=(2, 2), feature_vector=True)
                positive_descriptors.append(features)

                if self.params.image_rotations > 1:
                    # rotesc imaginea la 90 de grade clockwise si counter-clockwise
                    rotated_90_img = cv.rotate(resized_img, cv.ROTATE_90_CLOCKWISE)
                    features = hog(rotated_90_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                   cells_per_block=(2, 2), feature_vector=True)
                    positive_descriptors.append(features)

                    if self.params.image_rotations > 2:

                        rotated_270_img = cv.rotate(resized_img, cv.ROTATE_90_COUNTERCLOCKWISE)
                        features = hog(rotated_270_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                       cells_per_block=(2, 2), feature_vector=True)
                        positive_descriptors.append(features)

        positive_descriptors = np.array(positive_descriptors)
        return positive_descriptors

    def get_negative_descriptors(self):

        negative_descriptors = []
        num_images = 4000

        f = open("../antrenare/exemplePozitive/bboxes.pickle", 'rb')
        bboxes_dict = pickle.load(f)
        f.close()
        num_examples_per_image = self.params.number_negative_examples // num_images
        names = ['daphne', 'fred', 'shaggy', 'velma']
        for name in names:
            files = os.listdir(f"../antrenare/{name}")
            for idx in range(len(files)):
                print(f'Extragem exemple negative din imaginea {idx}_{name}')
                current_img = cv.imread(f"../antrenare/{name}/" + files[idx], cv.IMREAD_GRAYSCALE)
                num_rows = current_img.shape[0]
                num_cols = current_img.shape[1]

                filename = name + "_" + files[idx]
                bboxes = [pair[0] for pair in bboxes_dict[filename]]  # pair = (bbox, character_name)

                for k in range(num_examples_per_image):
                    no_overlay = False
                    while no_overlay is False:
                        x = np.random.randint(low=0, high=num_cols - self.params.dim_window_x)
                        y = np.random.randint(low=0, high=num_rows - self.params.dim_window_y)
                        patch = current_img[y:y + self.params.dim_window_y, x:x + self.params.dim_window_x]
                        patch_bb = [x, y, x + self.params.dim_window_x, y + self.params.dim_window_y]
                        ious = np.array([intersection_over_union(patch_bb, bb) for bb in bboxes])
                        if np.all(ious < 0.3):
                            no_overlay = True
                            descr = hog(patch, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                        cells_per_block=(2, 2), feature_vector=False)
                            negative_descriptors.append(descr.flatten())

        negative_descriptors = np.array(negative_descriptors)
        return negative_descriptors

    def train_classifier(self, train_examples, train_labels, with_mining):
        if not with_mining:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_{self.params.number_negative_examples}_'
                                         f'{self.params.number_positive_examples}_{self.params.resize_scale}')
            print(f'Am incarcat un model fara exemple puternic negative')
        else:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'HNM_best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_{self.params.number_negative_examples}_'
                                         f'{self.params.number_positive_examples}_{self.params.resize_scale}')
            print('Am incarcat un model antrenat cu exemple puternic negative')

        if os.path.exists(svm_file_name):
            self.best_model = pickle.load(open(svm_file_name, 'rb'))
            return

        best_accuracy, best_c = 0, 0
        best_model = None
        C = [10 ** -5, 10 ** -4, 10 ** -3, 10 ** -2, 10 ** -1, 10 ** 0]
        for c in C:
            print(f'Antrenam un clasificator pentru c={c}')
            model = LinearSVC(C=c)
            model.fit(train_examples, train_labels)
            accuracy = model.score(train_examples, train_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_c = c
                best_model = deepcopy(model)
        print(f'Performanta clasificatorului optim pt c={best_c}')
        pickle.dump(best_model, open(svm_file_name, 'wb'))

        self.best_model = best_model
        # vizualizeaza cat de bine sunt separate exemplele pozitive de cele negative dupa antrenare
        # ideal ar fi ca exemplele pozitive sa primeasca scoruri > 0, iar exemplele negative sa primeasca scoruri < 0
        scores = best_model.decision_function(train_examples)
        positive_scores = scores[train_labels > 0]
        negative_scores = scores[train_labels <= 0]

        # plt.plot(np.sort(positive_scores))
        # plt.plot(np.zeros(len(positive_scores)))
        # plt.plot(np.sort(negative_scores))
        # plt.xlabel('Nr example antrenare')
        # plt.ylabel('Scor clasificator')
        # plt.title('Distributia scorurilor clasificatorului pe exemplele de antrenare')
        # plt.legend(['Scoruri exemple pozitive', '0', 'Scoruri exemple negative'])
        # plt.show()

    def non_maximal_suppresion(self, image_detections, image_scores, image_size):

        # daca un bbox depaseste dimensiunea imaginii
        # aducem coltul dreapta-jos al bbox-ului la coltul dreapta-jos al imaginii
        x_out_of_bounds = np.where(image_detections[:, 2] > image_size[1])[0]
        y_out_of_bounds = np.where(image_detections[:, 3] > image_size[0])[0]
        print(x_out_of_bounds, y_out_of_bounds)

        image_detections[x_out_of_bounds, 2] = image_size[1]
        image_detections[y_out_of_bounds, 3] = image_size[0]

        sorted_indices = np.flipud(np.argsort(image_scores))
        sorted_image_detections = image_detections[sorted_indices]
        sorted_scores = image_scores[sorted_indices]

        is_maximal = np.ones(len(image_detections)).astype(bool)
        iou_threshold = 0.3  # NU SCHIMBA !!!
        for i in range(len(sorted_image_detections) - 1):
            if is_maximal[i] == True:  # == True
                for j in range(i + 1, len(sorted_image_detections)):
                    if is_maximal[j] == True:
                        if intersection_over_union(sorted_image_detections[i],
                                                   sorted_image_detections[j]) > iou_threshold:
                            is_maximal[j] = False
                        else:  # verificam daca centrul detectiei este in mijlocul detectiei cu scor mai mare
                            c_x = (sorted_image_detections[j][0] + sorted_image_detections[j][2]) / 2
                            c_y = (sorted_image_detections[j][1] + sorted_image_detections[j][3]) / 2
                            if sorted_image_detections[i][0] <= c_x <= sorted_image_detections[i][2] and \
                                    sorted_image_detections[i][1] <= c_y <= sorted_image_detections[i][3]:
                                is_maximal[j] = False
        return sorted_image_detections[is_maximal], sorted_scores[is_maximal]

    def run(self, rerun=True):

        test_images_path = os.path.join(self.params.dir_test_examples, '*.jpg')
        test_files = glob.glob(test_images_path)
        detections = None  # toate detectiile pe care le obtinem
        scores = np.array([])  # toate scorurile pe care le obtinem
        file_names = np.array([])  # array cu fisierele (pentru fiecare detectie dintr-o imagine, numele imaginii va aparea in array)

        w = self.best_model.coef_.T
        bias = self.best_model.intercept_[0]
        num_test_images = len(test_files)
        for i in range(num_test_images):
            start_time = timeit.default_timer()
            print(f'Procesam imaginea de testare {i}/{num_test_images}')
            big_image = cv.imread(test_files[i])

            image_scores = []
            image_detections = []
            image_pyr = image_pyramid(big_image, scale=self.params.resize_scale,
                                      minsize=(self.params.dim_window_x, self.params.dim_window_y))

            '''
                pentru fiecare imagine din piramida de imagini obtinuta,
                voi aplica algoritmul de sliding window
                extrag descriptorul pentru fiecare patch de dimensiune egala cu fereastra
            '''
            for (layer, img_bgr) in enumerate(image_pyr):
                # aplicam descriptorii HOG pe intreaga imagine
                img_gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
                hog_descriptor = hog(img_gray, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                     cells_per_block=(2, 2), feature_vector=False)

                num_cols = img_bgr.shape[1] // self.params.dim_hog_cell - 1
                num_rows = img_bgr.shape[0] // self.params.dim_hog_cell - 1
                # calculez dimensiunea (in celule) a ferestrei glisante
                num_cell_in_template_x = self.params.dim_window_x // self.params.dim_hog_cell - 1
                num_cell_in_template_y = self.params.dim_window_y // self.params.dim_hog_cell - 1

                # parcurg celulele din descritor si extrag grupuri de num_cell_in_template * num_cell_in_template celule
                for y in range(0, num_rows - num_cell_in_template_y):
                    for x in range(0, num_cols - num_cell_in_template_x):
                        descr = hog_descriptor[y:y + num_cell_in_template_y, x:x + num_cell_in_template_x].flatten()

                        if self.params.character is not None:
                            # Extract the pixel patch for color analysis
                            y_px = y * self.params.dim_hog_cell
                            x_px = x * self.params.dim_hog_cell
                            patch = img_bgr[y_px: y_px + self.params.dim_window_y, x_px: x_px + self.params.dim_window_x, :]

                            # Use only the color-specific part of your descriptor logic
                            color_descr = self.get_color_descriptors(patch)
                            descr = np.concatenate([descr, color_descr])

                        score = np.dot(descr, w)[0] + bias

                        if not rerun:
                            score_thresh = 0
                        else:
                            score_thresh = self.params.threshold
                        if score > score_thresh:  # posibila detectie (scorul setat de noi!)
                            # trebuie sa readucem coordonatele colturilor din spatiul imaginii redimensionate in spatiul imaginii initiale
                            # x1=100 in imaginea de la nivelul 1 este x=100 *scale = 150 in imaginea de la nivelul 0 (cea initiala)

                            f = (self.params.resize_scale ** layer)
                            x_min = int(x * self.params.dim_hog_cell * f)
                            y_min = int(y * self.params.dim_hog_cell * f)
                            x_max = int((x * self.params.dim_hog_cell + self.params.dim_window_x) * f)
                            y_max = int((y * self.params.dim_hog_cell + self.params.dim_window_y) * f)

                            image_scores.append(score)
                            image_detections.append([x_min, y_min, x_max, y_max])

            if len(image_detections) > 0:
                image_detections, image_scores = self.non_maximal_suppresion(np.array(image_detections),
                                                                             np.array(image_scores),
                                                                             big_image.shape)
            if len(image_scores) != 0:
                if detections is None:
                    detections = image_detections
                else:
                    detections = np.concatenate((detections, image_detections))
                scores = np.append(scores, image_scores)
                name = ntpath.basename(test_files[i])
                image_names = [name for _ in range(len(image_scores))]
                file_names = np.append(file_names, image_names)

            end_time = timeit.default_timer()
            print(f'Timpul de procesare al imaginii de testare {i}/{num_test_images} este {end_time - start_time}')

        if self.params.character is None:
            path = '../evaluare/fisiere_solutie/331_Bercaru_Alexandru/task1/'
        else:
            path = '../evaluare/fisiere_solutie/331_Bercaru_Alexandru/task2/'

        if self.params.character is None:
            np.save(path + 'detections_all_faces.npy', detections, allow_pickle=True)
            np.save(path + 'scores_all_faces.npy', scores, allow_pickle=True)
            np.save(path + 'file_names_all_faces.npy', file_names, allow_pickle=True)
        else:
            np.save(path + f'detections_{self.params.character}.npy', detections, allow_pickle=True)
            np.save(path + f'scores_{self.params.character}.npy', scores, allow_pickle=True)
            np.save(path + f'file_names_{self.params.character}.npy', file_names, allow_pickle=True)
        return detections, scores, file_names

    def hard_mining(self, detections, scores, file_names, training_data, training_labels, name, examples_cnt):
        # adauga exemplele fals pozitive la datele de antrenare
        print('Antrenam modelul cu exemple puternic negative din imaginile cu ' + name)
        max_hard_negative = examples_cnt

        false_detection_thresh = 0.3
        hard_negative_detections = []
        hard_negative_descriptors = []
        ground_truth_path = f'../antrenare/{name}_annotations.txt'
        ground_truth_file = np.loadtxt(ground_truth_path, dtype='str')
        ground_truth_file_names = np.array(ground_truth_file[:, 0])
        ground_truth_detections = np.array(ground_truth_file[:, 1:5], int)
        gt_characters = np.array(ground_truth_file[:, 5])

        # sortam detectiile dupa scorul lor
        sorted_indices = np.argsort(scores)[::-1]
        file_names = file_names[sorted_indices]
        scores = scores[sorted_indices]
        detections = detections[sorted_indices]

        for (detection_idx, detection) in enumerate(detections):
            indices_detections_on_image = np.where(ground_truth_file_names == file_names[detection_idx])[0]
            gt_detections_on_image = ground_truth_detections[indices_detections_on_image]
            characters_on_image = gt_characters[indices_detections_on_image]

            potential_hard_negative = True

            bbox_my_detection = detections[detection_idx]
            score = scores[detection_idx]

            for (detection_on_image_idx, bbox_gt) in enumerate(gt_detections_on_image):
                if intersection_over_union(bbox_my_detection, bbox_gt) > false_detection_thresh:
                    if self.params.character is None:
                        potential_hard_negative = False  # e detectie buna!
                    else:  # pentru recunoastere, fereastra e corecta daca este si acelasi personaj
                        if self.params.character == characters_on_image[detection_on_image_idx]:
                            potential_hard_negative = False

            if potential_hard_negative:  # and score > 0: # scorul este oricum pozitiv
                print(f'Detectia {detection_idx} este puternic negativa')

                file_name = file_names[detection_idx]
                img = cv.imread(f'../antrenare/{name}/{file_name}')
                x0, y0, x1, y1 = detection
                patch = img[y0:y1+1, x0:x1+1, :]
                # dam resize ca sa avem descriptori de aceeasi dimensiune
                patch = cv.resize(patch, (self.params.dim_window_x, self.params.dim_window_y), interpolation=cv.INTER_CUBIC)
                if self.params.character is None:
                    patch = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
                    descriptor = hog(patch, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                            cells_per_block=(2, 2), feature_vector=True)
                    hard_negative_descriptors.append(descriptor)
                else:
                    features = self.extract_full_feature_vector(patch)
                    hard_negative_descriptors.append(features)
                hard_negative_detections.append(detection)
                if len(hard_negative_detections) == max_hard_negative:
                    break

        # hard negative detections contine bboxes, eu am nevoie de descriptorii corespunzatori acelor patch-uri
        hard_negative_descriptors = np.array(hard_negative_descriptors).squeeze()
        print(f'Au fost gasite {len(hard_negative_detections)} detectii puternic negative')
        print(hard_negative_descriptors.shape)
        training_data = np.concatenate((training_data, hard_negative_descriptors), axis=0)
        training_labels = np.concatenate((training_labels, np.zeros(len(hard_negative_detections))), axis=0)

        svm = deepcopy(self.best_model)
        svm.fit(training_data, training_labels)

        self.best_model = deepcopy(svm)
        if self.params.character is None:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'HNM_best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_'
                                         f'{self.params.number_negative_examples}_{self.params.number_positive_examples}_{self.params.resize_scale}')
        else:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'{self.params.character}_HNM_best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_'
                                         f'{self.params.number_negative_examples}_{self.params.number_positive_examples}_{self.params.resize_scale}')
        pickle.dump(self.best_model, open(svm_file_name, 'wb'))

        scores = svm.decision_function(training_data)
        positive_scores = scores[training_labels > 0]
        negative_scores = scores[training_labels <= 0]

        # plt.plot(np.sort(positive_scores))
        # plt.plot(np.zeros(len(positive_scores)))
        # plt.plot(np.sort(negative_scores))
        # plt.xlabel('Nr example antrenare')
        # plt.ylabel('Scor clasificator')
        # plt.title('Distributia scorurilor clasificatorului dupa antrenarea cu exemple puternic negative')
        # plt.legend(['Scoruri exemple pozitive', '0', 'Scoruri exemple negative'])
        # plt.show()
        return training_data, training_labels

    def run_on_training_set(self, character_name):
        print(f'Rulam modelul de imaginile de antrenare, name={character_name}')
        detections = None
        scores = np.array([])
        file_names = np.array([])
        w = self.best_model.coef_.T
        bias = self.best_model.intercept_[0]

        path = f'../antrenare/{character_name}'
        test_images_path = os.path.join(path, '*.jpg')
        test_files = glob.glob(test_images_path)
        random.shuffle(test_files)
        test_files = test_files[:100]
        num_test_images = len(test_files)

        for i in range(num_test_images):
            start_time = timeit.default_timer()
            print(f'Procesam imaginea de testare {i}/{num_test_images} pentru {character_name}')
            big_image = cv.imread(test_files[i])
            image_scores = []
            image_detections = []

            image_pyr = image_pyramid(big_image, scale=self.params.resize_scale,
                                      minsize=(self.params.dim_window_x, self.params.dim_window_y))
            for (layer, img_bgr) in enumerate(image_pyr):
                img_gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
                hog_descriptor = hog(img_gray, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                                     cells_per_block=(2, 2), feature_vector=False)

                num_cols = img_bgr.shape[1] // self.params.dim_hog_cell - 1
                num_rows = img_bgr.shape[0] // self.params.dim_hog_cell - 1
                num_cell_in_template_x = self.params.dim_window_x // self.params.dim_hog_cell - 1
                num_cell_in_template_y = self.params.dim_window_y // self.params.dim_hog_cell - 1

                for y in range(0, num_rows - num_cell_in_template_y):
                    for x in range(0, num_cols - num_cell_in_template_x):

                        descr = hog_descriptor[y:y + num_cell_in_template_y, x:x + num_cell_in_template_x].flatten()

                        if self.params.character is not None:
                            # Extract the pixel patch for color analysis
                            y_px = y * self.params.dim_hog_cell
                            x_px = x * self.params.dim_hog_cell
                            patch = img_bgr[y_px: y_px + self.params.dim_window_y, x_px: x_px + self.params.dim_window_x, :]

                            # Use only the color-specific part of your descriptor logic
                            color_descr = self.get_color_descriptors(patch)
                            descr = np.concatenate([descr, color_descr])

                        score = np.dot(descr, w)[0] + bias
                        if score > 0:
                            f = (self.params.resize_scale ** layer)
                            x_min = int(x * self.params.dim_hog_cell * f)
                            y_min = int(y * self.params.dim_hog_cell * f)
                            x_max = int((x * self.params.dim_hog_cell + self.params.dim_window_x) * f)
                            y_max = int((y * self.params.dim_hog_cell + self.params.dim_window_y) * f)

                            image_scores.append(score)
                            image_detections.append([x_min, y_min, x_max, y_max])

            if len(image_detections) > 0:
                image_detections, image_scores = self.non_maximal_suppresion(np.array(image_detections),np.array(image_scores),big_image.shape)
            if len(image_scores) != 0:
                if detections is None:
                    detections = image_detections
                else:
                    detections = np.concatenate((detections, image_detections))
                scores = np.append(scores, image_scores)
                name = ntpath.basename(test_files[i])
                image_names = [name for _ in range(len(image_scores))]
                file_names = np.append(file_names, image_names)

            end_time = timeit.default_timer()
            print(f'Timpul de procesare al imaginii de testare {i}/{num_test_images} din folderul {character_name} este {end_time - start_time}')
        return detections, scores, file_names

    def extract_full_feature_vector(self, patch_bgr):
        # patch_bgr este (dim_window_y, dim_window_x)
        patch_gray = cv.cvtColor(patch_bgr, cv.COLOR_BGR2GRAY)
        hog_feat = hog(patch_gray,
                       pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                       cells_per_block=(2, 2),
                       feature_vector=True)
        color_feat = self.get_color_descriptors(img_bgr=patch_bgr)

        return np.concatenate([hog_feat, color_feat])
    def get_color_descriptors(self, img_bgr):

        img_hsv = cv.cvtColor(img_bgr, cv.COLOR_BGR2HSV)
        h_channel = img_hsv[:, :, 0]
        s_channel = img_hsv[:, :, 1]

        h_small = cv.resize(h_channel, (6, 6), interpolation=cv.INTER_AREA).flatten()
        s_small = cv.resize(s_channel, (6, 6), interpolation=cv.INTER_AREA).flatten()

        h_feat = h_small / 180.0
        s_feat = s_small / 255.0
        return np.concatenate([h_feat, s_feat])

