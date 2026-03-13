from parameters import *
from visualize import *
from facial_detector import *
from utils import evaluate_results_task1


def run_task_1():
    params: Parameters = Parameters()
    params.dim_window_x = 36
    params.dim_window_y = 48
    params.dim_hog_cell = 6

    params.number_positive_examples = 6451  # numarul de fete din imaginile de antrenare
    params.number_negative_examples = 12000

    params.threshold = 2.5  # toate ferestrele cu scorul > threshold si maxime locale devin detectii
    params.has_annotations = True
    params.has_mined = True

    params.image_rotations = 3  # 1, 2 sau 3
    if params.image_rotations != 0:
        params.number_positive_examples += params.number_positive_examples * params.image_rotations

    facial_detector: FacialDetector = FacialDetector(params)

    # Pasii 1+2+3. Incarcam exemplele pozitive (cropate) si exemple negative generate
    # verificam daca sunt deja existente
    positive_features_path = os.path.join(params.dir_save_files,
                                          f'descriptoriExemplePozitive_{params.dim_window_x}-{params.dim_window_y}_'
                                          f'{params.dim_hog_cell}_{params.number_negative_examples}_{params.number_positive_examples}'
                                          f'_{params.resize_scale}.npy')

    if os.path.exists(positive_features_path):
        positive_features = np.load(positive_features_path)
        print('Am incarcat descriptorii pentru exemplele pozitive')
    else:
        print('Construim descriptorii pentru exemplele pozitive:')
        positive_features = facial_detector.get_positive_descriptors()
        np.save(positive_features_path, positive_features)
        print(f'Am salvat descriptorii pentru exemplele pozitive in fisierul {positive_features_path}')

    # exemple negative
    negative_features_path = os.path.join(params.dir_save_files,
                                          f'descriptoriExempleNegative_{params.dim_window_x}-{params.dim_window_y}_'
                                          f'{params.dim_hog_cell}_{params.number_negative_examples}_{params.number_positive_examples}'
                                          f'_{params.resize_scale}.npy')

    if os.path.exists(negative_features_path):
        negative_features = np.load(negative_features_path)
        print('Am incarcat descriptorii pentru exemplele negative')
    else:
        print('Construim descriptorii pentru exemplele negative:')
        negative_features = facial_detector.get_negative_descriptors()
        np.save(negative_features_path, negative_features)
        print(f'Am salvat descriptorii pentru exemplele negative in fisierul {negative_features_path}')

    print(positive_features.shape)
    print(negative_features.shape)

    # Pasul 4. Invatam clasificatorul liniar
    training_examples = np.concatenate((np.squeeze(positive_features), np.squeeze(negative_features)), axis=0)
    train_labels = np.concatenate((np.ones(params.number_positive_examples), np.zeros(negative_features.shape[0])))
    facial_detector.train_classifier(training_examples, train_labels, with_mining=True)

    solution_path_root = "../evaluare/fisiere_solutie/331_Bercaru_Alexandru/"
    ground_truth_path_root = "../validare/"
    solution_path = solution_path_root + "task1/"
    ground_truth_path = ground_truth_path_root + "task1_gt_validare.txt"

    if not os.path.exists(solution_path):
        os.makedirs(solution_path)
        print('directory created: {} '.format(solution_path))
    else:
        print('directory {} exists '.format(solution_path))

    if not params.has_mined:
        # rulam detectorul pe subseturi din setul de antrenare
        detections, scores, file_names = facial_detector.run_on_training_set('fred')
        training_examples, train_labels = facial_detector.hard_mining(detections, scores, file_names, training_examples, train_labels, 'fred', examples_cnt=2000)
        detections, scores, file_names = facial_detector.run_on_training_set('velma')
        training_examples, train_labels = facial_detector.hard_mining(detections, scores, file_names, training_examples, train_labels, 'velma', examples_cnt=2000)
        detections, scores, file_names = facial_detector.run_on_training_set('shaggy')
        training_examples, train_labels = facial_detector.hard_mining(detections, scores, file_names, training_examples, train_labels, 'shaggy', examples_cnt=2000)

    # rulam  detectorul pe datele de validare
    detections, scores, file_names = facial_detector.run(rerun=True)

    # evaluate_results_task1(solution_path, ground_truth_path)
    params.has_annotations = False
    if params.has_annotations:  # setul de validare
        show_detections_with_ground_truth(detections, scores, file_names, params)
    else:  # setul de testare
        show_detections_without_ground_truth(detections, scores, file_names, params)  # doar le salveaza, nu le afiseaza
