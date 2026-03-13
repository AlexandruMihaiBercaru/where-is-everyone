import os


class Parameters:
    def __init__(self):
        # path-uri pentru directoare
        self.character = None
        self.base_dir = '../antrenare'
        self.dir_pos_examples = os.path.join(self.base_dir, 'exemplePozitive')
        # self.dir_test_examples = os.path.join(self.base_dir, '../validare/validare')
        # self.dir_test_examples = os.path.join(self.base_dir, '../evaluare/fake_test')
        self.dir_test_examples = os.path.join(self.base_dir, '../testare')
        self.dir_validaation_examples = os.path.join(self.base_dir, '../validare/validare')
        self.path_annotations = os.path.join(self.base_dir, '../validare/task1_gt_validare.txt')

        self.dir_save_files = '../salveazaFisiere'
        if not os.path.exists(self.dir_save_files):
            os.makedirs(self.dir_save_files)
            print('directory created: {} '.format(self.dir_save_files))
        else:
            print('directory {} exists '.format(self.dir_save_files))

        self.dim_window_x = 36
        self.dim_window_y = 36
        self.dim_hog_cell = 6
        self.dim_descriptor_cell = 36
        self.overlap = 0.3

        self.number_positive_examples = 5000
        self.number_negative_examples = 5000

        self.threshold = 0
        self.resize_scale = 1.1

        self.has_annotations = False
        self.image_rotations = 0


