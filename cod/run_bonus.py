import numpy as np
from ultralytics import YOLO
from parameters import *

#  antrenarea

# model = YOLO('yolov8n.pt')
#
# model.train(
#     data='data.yaml',
#     epochs=15,
#     imgsz=320,
#     batch=8,
#     device='cpu',
#     workers=2,
#     cache=True,
#     lr0=0.001,
#     optimizer='AdamW'
# )


def run_bonus_task1_task2():
    model = YOLO('runs/detect/train/weights/best.pt')
    all_detections_list = []
    all_scores_list = []
    all_filenames_list = []
    all_classes_list = []

    # TODO: inlocuieste cu testare
    base_dir = '../testare'
    # base_dir = '../evaluare/fake_test/'
    # base_dir = '../validare/validare'
    solution_path_root = "../evaluare/fisiere_solutie/331_Bercaru_Alexandru/bonus/"
    ground_truth_path_root = "../validare/"

    files = os.listdir(base_dir)
    for file in files:
        results = model.predict(base_dir + '/' + file, device='cpu')
        for r in results:
            if len(r.boxes) > 0:
                bboxes = r.boxes.xyxy.cpu().numpy()
                scores = r.boxes.conf.cpu().numpy()
                classes = r.boxes.cls.cpu().numpy()
                file_names = [file] * len(classes)

                all_detections_list.append(bboxes)
                all_scores_list.append(scores)
                all_filenames_list.extend(file_names)
                all_classes_list.append(classes)

    if len(all_detections_list) > 0:
        detections_all_faces = np.vstack(all_detections_list)
        scores_all_faces = np.concatenate(all_scores_list)
        file_names_all_faces = np.array(all_filenames_list)
        classes_all_faces = np.concatenate(all_classes_list)
    else:
        detections_all_faces = np.empty((0, 4))
        scores_all_faces = np.array([])
        file_names_all_faces = np.array([])
        classes_all_faces = np.array([])

    print(detections_all_faces.shape)
    print(scores_all_faces.shape)
    print(file_names_all_faces.shape)
    print(classes_all_faces.shape)

    # --- task 1 ----

    dir_save_files = '../evaluare/fisiere_solutie/331_Bercaru_Alexandru/bonus/task1/'
    if not os.path.exists(dir_save_files):
        os.makedirs(dir_save_files)
        print('directory created: {} '.format(dir_save_files))
    else:
        print('directory {} exists '.format(dir_save_files))

    np.save(dir_save_files + 'detections_all_faces.npy', detections_all_faces, allow_pickle=True)
    np.save(dir_save_files + 'scores_all_faces.npy', scores_all_faces, allow_pickle=True)
    np.save(dir_save_files + 'file_names_all_faces.npy', file_names_all_faces, allow_pickle=True)

    # solution_path = solution_path_root + "task1/"
    # ground_truth_path = ground_truth_path_root + "task1_gt_validare.txt"
    #
    # evaluate_results_task1(solution_path, ground_truth_path, bonus=1)

    # --- task 2 -----

    dir_save_files = '../evaluare/fisiere_solutie/331_Bercaru_Alexandru/bonus/task2/'
    # solution_path = solution_path_root + "task2/"
    if not os.path.exists(dir_save_files):
        os.makedirs(dir_save_files)
        print('directory created: {} '.format(dir_save_files))
    else:
        print('directory {} exists '.format(dir_save_files))

    names = ['fred', 'daphne', 'shaggy', 'velma']
    for (idx, name) in enumerate(names):
        indices = np.where(classes_all_faces == idx)
        detections_character = detections_all_faces[indices]
        scores_character = scores_all_faces[indices]
        file_names_character = file_names_all_faces[indices]
        np.save(dir_save_files + f'detections_{name}.npy', detections_character, allow_pickle=True)
        np.save(dir_save_files + f'scores_{name}.npy', scores_character, allow_pickle=True)
        np.save(dir_save_files + f'file_names_{name}.npy', file_names_character, allow_pickle=True)

        # ground_truth_path = ground_truth_path_root + f"task2_{name}_gt_validare.txt"
        #
        # evaluate_results_task2(solution_path, ground_truth_path, character=name, bonus=1)





