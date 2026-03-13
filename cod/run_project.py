from run_task1 import run_task_1
from run_task2 import run_task_2
from run_bonus import run_bonus_task1_task2
from extract_patches import extract_positive_examples, format_train_val
import os
'''
daca din vreun motiv current working directory-ul nu este setat la folderul cod (ci cu un nivel deasupra),
atunci rulati comanda:
os.chdir('cod')
'''
# functiile care formateaza datele si le pregatesc pentru procesare
extract_positive_examples()
format_train_val()

# task-urile de detectie si recunoastere - HOG + SVM
run_task_1()
run_task_2()

# bonus: yolov8
run_bonus_task1_task2()
