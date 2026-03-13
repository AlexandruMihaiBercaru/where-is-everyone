
Librariile necesare pentru rularea solutiei:

numpy==2.2.6
opencv-python==4.12.0.88
matplotlib==3.10.6
scikit-learn==1.7.2
scikit-image==0.25.2
ultralytics==8.4.5
imutils==0.5.4

Directorul 'cod' contine toate script-urile cu codul sursa elaborat pentru rezolvarea temei.
Directorul 'salveazaFisere' contine descriptorii si modelele corespunzatoare parametrilor setati in cod.

Apelurile necesare se gasesc in script-ul 'run_project.py'. Acesta ar trebui sa contina 5 apeluri de functii:
- extract_patches() si format_train_val(), care prepara datele
- run_task_1(), pentru task-ul de detectie faciala
(fisierele .npy cu output-ul ar trebui sa se gaseasca la calea ../evaluare/fisiere_solutie/331_Bercaru_Alexandru/task1)
- run_task_2(), pentru task-ul de recunoastere faciala
(fisierele .npy cu output-ul ar trebui sa se gaseasca la calea ../evaluare/fisiere_solutie/331_Bercaru_Alexandru/task2)
- run_bonus_task1_task2(), care ruleaza un model yolov8 pentru detectie faciala
(fisierele .npy cu output-ul ar trebui sa se gaseasca la calea ../evaluare/fisiere_solutie/331_Bercaru_Alexandru/bonus)

Directorul 'cod' ar trebui sa se afle la acelasi nivel al sistemului de fisiere cu directoarele 'antrenare/', 'testare/', 'validare/' si 'evaluare/'
De asemenea, in fisierul parameters.py, variabila dir_test_examples ar trebui sa fie setata la '../testare'


