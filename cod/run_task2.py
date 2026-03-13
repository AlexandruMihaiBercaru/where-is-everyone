import random
from facial_detector import *
from character_detector import *
from visualize import *
from parameters import *
from utils import evaluate_results_task2


def set_parameters_for_character(dim_window_x, dim_window_y, dim_hog_cell, score_thresh, character):
    p: Parameters = Parameters()
    p.dim_window_x = dim_window_x
    p.dim_window_y = dim_window_y
    p.dim_hog_cell = dim_hog_cell
    p.threshold = score_thresh
    p.character = character
    p.image_rotations = 3
    p.character_annotations = f'../validare/task2_{p.character}_gt_validare.txt'
    return p


def run_task_2():

    fred_params = set_parameters_for_character(36, 48, 6, 1.8, 'fred')
    velma_params = set_parameters_for_character(36, 36, 6, 1.8, 'velma')
    shaggy_params = set_parameters_for_character(24, 36, 6, 2, 'shaggy')
    daphne_params = set_parameters_for_character(30, 36, 5, 1.7, 'daphne')
    fred_detector: CharacterDetector = CharacterDetector(fred_params, 'fred')
    velma_detector: CharacterDetector = CharacterDetector(velma_params, 'velma')
    shaggy_detector: CharacterDetector = CharacterDetector(shaggy_params, 'shaggy')
    daphne_detector: CharacterDetector = CharacterDetector(daphne_params, 'daphne')

    parameters = [fred_params, velma_params, shaggy_params, daphne_params]
    detectors = [fred_detector, velma_detector, shaggy_detector, daphne_detector]
    solution_path = "../evaluare/fisiere_solutie/331_Bercaru_Alexandru/task2/"
    run_detector = [1, 1, 1, 1]
    has_hnm = [True, True, True, True]

    for (idx, params) in enumerate(parameters):
        detector = detectors[idx]
        character_name = params.character.upper()
        if run_detector[idx] != 0:
            positive_features_path = os.path.join(params.dir_save_files,
                                                  f'{character_name}_descriptoriExemplePozitive_{params.dim_window_x}-{params.dim_window_y}_'
                                                  f'{params.dim_hog_cell}_{params.resize_scale}.npy')

            if os.path.exists(positive_features_path):
                positive_features = np.load(positive_features_path)
                params.number_positive_examples = positive_features.shape[0]
                print('Am incarcat descriptorii pentru exemplele pozitive')
            else:
                print('Construim descriptorii pentru exemplele pozitive:')
                positive_features, params.number_positive_examples = detector.get_positive_descriptors_character()
                np.save(positive_features_path, positive_features)
                print(f'Am salvat descriptorii pentru exemplele pozitive in fisierul {positive_features_path}')

            # exemple negative
            negative_features_path = os.path.join(params.dir_save_files,
                                                  f'{character_name}_descriptoriExempleNegative_{params.dim_window_x}-{params.dim_window_y}_'
                                                  f'{params.dim_hog_cell}_{params.resize_scale}.npy')

            if os.path.exists(negative_features_path):
                negative_features = np.load(negative_features_path)
                params.number_negative_examples = negative_features.shape[0]
                print('Am incarcat descriptorii pentru exemplele negative')
            else:
                print('Construim descriptorii pentru exemplele negative:')
                negative_features, params.number_negative_examples = detector.get_negative_descriptors_character()
                np.save(negative_features_path, negative_features)
                print(f'Am salvat descriptorii pentru exemplele negative in fisierul {negative_features_path}')

            print(positive_features.shape, params.number_positive_examples)
            print(negative_features.shape, params.number_negative_examples)

            training_examples = np.concatenate((np.squeeze(positive_features), np.squeeze(negative_features)), axis=0)
            train_labels = np.concatenate((np.ones(params.number_positive_examples), np.zeros(negative_features.shape[0])))
            detector.train_classifier_recognition(training_examples, train_labels, with_mining=has_hnm[idx])

            if not os.path.exists(solution_path):
                os.makedirs(solution_path)
                print(f'directory created: {solution_path}')
            else:
                print(f'directory {solution_path} exists')

            ground_truth_path = params.character_annotations

            # pentru antrenare cu exemple puternic negative, voi rula algoritmul
            # pe un subset de imagini din folderul altui personaj
            # voi penaliza mai multe imagini fals pozitive cu scor mare
            if not has_hnm[idx]:
                character_list = ['fred', 'velma', 'shaggy', 'daphne']
                character_list.remove(params.character)
                random.shuffle(character_list)

                character_detections, character_scores, character_file_names = detector.run_on_training_set(character_list[0])
                training_examples, training_labels = detector.hard_mining(character_detections, character_scores, character_file_names, training_examples, train_labels, character_list[0], examples_cnt=2000)
                character_detections, character_scores, character_file_names = detector.run_on_training_set(character_list[1])
                training_examples, training_labels = detector.hard_mining(character_detections, character_scores, character_file_names, training_examples, train_labels, character_list[1], examples_cnt=2000)

            character_detections, character_scores, character_file_names = detector.run(rerun=True)

            # evaluate_results_task2(solution_path, ground_truth_path, params.character)

            show_detections_without_ground_truth(character_detections, character_scores, character_file_names, params) # doar le salveaza


