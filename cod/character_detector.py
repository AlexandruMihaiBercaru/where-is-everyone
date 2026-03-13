import os

import numpy as np

from facial_detector import *


class CharacterDetector(FacialDetector):
    def __init__(self, params: Parameters, character):
        super().__init__(params)
        self.best_model = None
        self.character = character

    def get_positive_descriptors_character(self):
        positive_images = []
        files = os.listdir(self.params.dir_pos_examples)
        for file in files:
            if file[-3:] == 'jpg':
                character_in_image = file.split("_")[-1].split(".")[0]
                if character_in_image == self.character:
                    positive_images.append(file)

        num_character_faces = len(positive_images)
        positive_descriptors = []
        print(f'Calculam descriptorii pentru {num_character_faces} exemple cu {self.character}...')

        for idx in range(num_character_faces):

            print(f'Procesam exemplul pozitiv {idx}')
            img_bgr = cv.imread(f'../antrenare/exemplePozitive/{positive_images[idx]}')
            resized_img = cv.resize(img_bgr, (self.params.dim_window_x, self.params.dim_window_y), interpolation=cv.INTER_CUBIC)
            features = self.extract_full_feature_vector(resized_img)
            # features = hog(resized_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
            #                cells_per_block=(2, 2), feature_vector=True)
            positive_descriptors.append(features)
            if self.params.image_rotations > 0:
                flipped_img = np.fliplr(resized_img)
                features = self.extract_full_feature_vector(flipped_img)
                # features = hog(np.fliplr(resized_img),
                #                pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                #                cells_per_block=(2, 2), feature_vector=True)
                positive_descriptors.append(features)
                if self.params.image_rotations > 1:
                    rotated_90_img = cv.rotate(resized_img, cv.ROTATE_90_CLOCKWISE)
                    features = self.extract_full_feature_vector(rotated_90_img)
                    # features = hog(rotated_90_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                    #                cells_per_block=(2, 2), feature_vector=True)
                    positive_descriptors.append(features)
                    if self.params.image_rotations > 2:
                        rotated_270_img = cv.rotate(resized_img, cv.ROTATE_90_COUNTERCLOCKWISE)
                        features = self.extract_full_feature_vector(rotated_270_img)
                        # features = hog(rotated_270_img, pixels_per_cell=(self.params.dim_hog_cell, self.params.dim_hog_cell),
                        #                cells_per_block=(2, 2), feature_vector=True)
                        positive_descriptors.append(features)

        positive_descriptors = np.array(positive_descriptors)
        return positive_descriptors, len(positive_descriptors)

    def get_negative_descriptors_character(self):
        negative_descriptors = []
        num_images = 4000

        f = open("../antrenare/exemplePozitive/bboxes.pickle", 'rb')
        bboxes_dict = pickle.load(f)
        f.close()

        # extrag 8000 de patch-uri fara fete (am setat iou < 0.01)

        extracted_random = 4000
        num_examples_per_image = extracted_random // num_images
        names = ['daphne', 'fred', 'shaggy', 'velma']
        for name in names:
            files = os.listdir(f"../antrenare/{name}")
            for idx in range(len(files)):
                print(f'Extragem aleator {num_examples_per_image} exemple negative din imaginea {idx}_{name}')
                current_img = cv.imread(f"../antrenare/{name}/" + files[idx])
                num_rows = current_img.shape[0]
                num_cols = current_img.shape[1]

                filename = name + "_" + files[idx]
                bboxes = [pair[0] for pair in bboxes_dict[filename]]  # pair = (bbox, character_name)

                for k in range(num_examples_per_image):
                    no_overlay = False
                    while no_overlay is False:
                        x = np.random.randint(low=0, high=num_cols - self.params.dim_window_x)
                        y = np.random.randint(low=0, high=num_rows - self.params.dim_window_y)
                        patch = current_img[y:y + self.params.dim_window_y, x:x + self.params.dim_window_x, :]  # BGR
                        patch_bb = [x, y, x + self.params.dim_window_x, y + self.params.dim_window_y]
                        ious = np.array([intersection_over_union(patch_bb, bb) for bb in bboxes])
                        if np.all(ious < 0.01):
                            no_overlay = True
                            features = self.extract_full_feature_vector(patch)
                            negative_descriptors.append(features)

        # la patch-urile fara fete, adaug ca date negative fetele cu ”non-personajul” pe care vreau sa-l detectez
        negative_images = []
        files = os.listdir(self.params.dir_pos_examples)
        for file in files:
            if file[-3:] == 'jpg':
                character_in_image = file.split("_")[-1].split(".")[0]
                if character_in_image != self.character:
                    negative_images.append(file)

        print(f'Calculam descriptorii pentru {len(negative_images)} exemple fara {self.character}...')

        for idx in range(len(negative_images)):  # sau setez sa fie max 2000 (dau shuffle la negative_images inainte)
            print(f'Procesam exemplul negativ {idx} pentru {self.params.character}')
            img = cv.imread(f'../antrenare/exemplePozitive/{negative_images[idx]}')
            resized_img = cv.resize(img, (self.params.dim_window_x, self.params.dim_window_y), interpolation=cv.INTER_CUBIC)
            features = self.extract_full_feature_vector(resized_img)

            negative_descriptors.append(features)
            if self.params.image_rotations > 0:
                flipped_patch = np.fliplr(resized_img)
                features = self.extract_full_feature_vector(flipped_patch)
                negative_descriptors.append(features)

        negative_descriptors = np.array(negative_descriptors)
        return negative_descriptors, len(negative_descriptors)

    def train_classifier_recognition(self, train_examples, train_labels, with_mining):
        if not with_mining:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'{self.character}_best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_'
                                         f'{self.params.number_negative_examples}_{self.params.number_positive_examples}_{self.params.resize_scale}')
        else:
            svm_file_name = os.path.join(self.params.dir_save_files,
                                         f'{self.character}_HNM_best_model_{self.params.dim_window_x}-{self.params.dim_window_y}_{self.params.dim_hog_cell}_'
                                         f'{self.params.number_negative_examples}_{self.params.number_positive_examples}_{self.params.resize_scale}')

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

        plt.plot(np.sort(positive_scores))
        plt.plot(np.zeros(len(positive_scores)))
        plt.plot(np.sort(negative_scores))
        plt.xlabel('Nr example antrenare')
        plt.ylabel('Scor clasificator')
        plt.title('Distributia scorurilor clasificatorului pe exemplele de antrenare')
        plt.legend([f'Scoruri exemple {self.character}', '0', f'Scoruri exemple non-{self.character}'])
        plt.show()


