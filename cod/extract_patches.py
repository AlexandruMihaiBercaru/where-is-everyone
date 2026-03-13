import os
import random

from parameters import *
import cv2 as cv
import pickle


def extract_positive_examples():
    names = ['daphne', 'fred', 'shaggy', 'velma']
    positive_example_cnt = 0
    patches_dict = {}

    for n in names:
        print(f'Procesez pozele cu {n}')
        annotations_file_path = f'../antrenare/{n}_annotations.txt'
        with open(annotations_file_path, 'r') as file:
            for line in file:
                line = line.split()
                file_name = line[0]
                x1, y1, x2, y2 = [int(x) for x in line[1:5]]
                character_name = line[5]
                image_path = f"../antrenare/{n}/{file_name}"

                img = cv.imread(image_path)
                face_patch = img[y1:y2 + 1, x1:x2 + 1, :].copy()
                patch_name = f"{n}_{file_name[:4]}_{character_name}.jpg"

                pos_example_folder = "../antrenare/exemplePozitive/"
                if not os.path.exists(pos_example_folder):
                    os.makedirs(pos_example_folder)
                cv.imwrite(pos_example_folder + patch_name, face_patch)
                positive_example_cnt += 1

                # salvez bbox in dictionar
                image_name = n + "_" + file_name
                bbox = [x1, y1, x2, y2]
                if image_name not in patches_dict:
                    patches_dict[image_name] = [(bbox, character_name)]
                else:
                    bboxes_list = patches_dict[image_name]
                    bboxes_list.append((bbox, character_name))
                    patches_dict[image_name] = bboxes_list

    print(f"Am salvat {positive_example_cnt} exemple pozitive")
    with open(f'{pos_example_folder}/bboxes.pickle', 'wb') as f:
        pickle.dump(patches_dict, f)
    print(f"Am salvat dictionarul cu bounding boxes.")


# extract_positive_examples()  # a fost rulat o singura data, pentru a obtine fetele

def reformat(bbox, current_character, W, H):
    xmin, ymin, xmax, ymax = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    box_width, box_height = xmax - xmin, ymax - ymin
    x_center = (xmin + box_width // 2) / W
    y_center = (ymin + box_height // 2) / H
    width = box_width / W
    height = box_height / H
    result = None
    match current_character:
        case 'fred':
            result = 0
        case 'daphne':
            result = 1
        case 'shaggy':
            result = 2
        case 'velma':
            result = 3
        case 'unknown':
            result = None
    return result, x_center, y_center, width, height


# pentru modelul YOLO
def format_train_val():
    for folder in ['../yoloDataset/images/train/', '../yoloDataset/labels/train/',
                   '../yoloDataset/images/val/', '../yoloDataset/labels/val/']:
        os.makedirs(folder, exist_ok=True)

    total_train, total_val = 400, 80
    f = open("../antrenare/exemplePozitive/bboxes.pickle", 'rb')
    annotations_dict = pickle.load(f)
    f.close()

    names = ['daphne', 'fred', 'shaggy', 'velma']
    for character_name in names:
        print(f'Procesam adnotarile pentru {character_name}')
        base_dir = f'../antrenare/{character_name}'
        train_per_folder, val_per_folder = total_train // 4, total_val // 4
        folder_images = os.listdir(base_dir)
        random.shuffle(folder_images)

        train_images = folder_images[:train_per_folder]
        val_images = folder_images[train_per_folder:val_per_folder+train_per_folder]

        for (idx, image_name) in enumerate(train_images):
            print(f'Procesam imaginea {idx} din setul de train - {image_name}')
            img = cv.imread(base_dir + '/' + image_name)

            new_image_name = character_name + '_' + image_name[:4] + ".jpg"
            cv.imwrite('../yoloDataset/images/train/' + new_image_name, img)

            file = open('../yoloDataset/labels/train/' + character_name + '_' + image_name[:4] + '.txt', 'w')
            faces_in_image = annotations_dict[new_image_name]
            for gt_detection in faces_in_image:
                bbox, current_character = gt_detection[0], gt_detection[1]
                result, x_center, y_center, width, height = reformat(bbox, current_character, img.shape[1], img.shape[0])
                if result is not None:
                    file.write(f'{result} {str(x_center)} {str(y_center)} {str(width)} {str(height)}\n')
            file.close()

        for (idx, image_name) in enumerate(val_images):
            print(f'Procesam imaginea {idx} din setul de validare - {image_name}')
            img = cv.imread(base_dir + '/' + image_name)

            new_image_name = character_name + '_' + image_name[:4] + ".jpg"
            cv.imwrite('../yoloDataset/images/val/' + new_image_name, img)

            file = open('../yoloDataset/labels/val/' + character_name + '_' + image_name[:4] + '.txt', 'w')
            faces_in_image = annotations_dict[new_image_name]
            for gt_detection in faces_in_image:
                bbox, current_character = gt_detection[0], gt_detection[1]
                result, x_center, y_center, width, height = reformat(bbox, current_character, img.shape[1], img.shape[0])
                if result is not None:
                    file.write(f'{result} {str(x_center)} {str(y_center)} {str(width)} {str(height)}\n')
            file.close()


# format_train_val()




