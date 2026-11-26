# ЛР7, варіант 2: ансамбль детекторів контейнерів TRUDI

У цьому проєкті використано офіційне розбиття TRUDI із ЛР6: 231/77/75 кадрів
train/val/test і 2706/1561/1068 рамок цільового класу. `container` та
`tank_container` об'єднано; `trailer` не є ціллю. Базова модель — Faster R-CNN
`../lab6/lab4/runs/trudi_lr4_scale_aug/best.pt` і її збережені прогнози.
Додаткові члени — Faster R-CNN із продовженням навчання на рідній деталізації
TRUDI з ЛР6 та RetinaNet ResNet50 FPN. Backbone RetinaNet ініціалізується сумісними
вагами з ЛР6, а власна голова навчається на TRUDI train. Отже, є три члени двох
архітектур. Вибір епохи, ваг WBF,
порогів і, за наявності, параметрів фактора відбувається лише на val.

## Запуск

Потрібні Python 3.10+ та пакети з `requirements.txt`. Дані TRUDI й checkpoint
ЛР6 у репозиторій не входять: розмістіть папку `lab6` поруч із цим проєктом
або задайте `LAB6_ROOT` і, за потреби, `TRUDI_DATA_ROOT`. Структура ЛР6:
`lab6/datasets/trudi/coco/aerial/{train,val,test}/annotations.json` і зображення,
а також `lab6/lab4/runs/trudi_lr4_scale_aug/` та
`lab6/lab4/runs/trudi_lr4_continue_native/` з checkpoint і прогнозами.
З кореня цього проєкту:

```powershell
python lr7/train_retinanet.py train --head-only --epochs 8 --lr 0.0005 --output runs/retinanet_head
python lr7/train_retinanet.py evaluate --checkpoint runs/retinanet_head/best.pt --split val --score-thresh 0.001 --max-detections 1000 --output runs/retinanet_head/val_broad1000_predictions.json.gz
python lr7/train_retinanet.py evaluate --checkpoint runs/retinanet_head/best.pt --split test --score-thresh 0.001 --max-detections 1000 --output runs/retinanet_head/test_predictions.json.gz
python lr7/benchmark_faster.py
python lr7/benchmark_faster.py --checkpoint ../lab6/lab4/runs/trudi_lr4_continue_native/best.pt --output results/faster_native_cost.json
python lr7/segment_context.py
python lr7/analyze.py --retina-val runs/retinanet_head/val_broad1000_predictions.json.gz --retina-test runs/retinanet_head/test_predictions.json.gz --spatial results/context_masks.npz --spatial-kind road
python lr7/build_report.py --history runs/retinanet_head/history.json
python lr7/export_predictions.py
```

Для контрольного порівняння також виконано повне донавчання: 2 епохи в
`runs/retinanet`, а потім 10 епох з `--resume` в `runs/retinanet_continue`.
`--resume` відновлює ваги моделі, але створює новий оптимізатор, тому це
продовження з нового стану оптимізації. Вибрано режим із зафіксованим backbone
за validation mAP. Якщо модель продовжена окремим запуском, використовуйте
`--resume` і новий `--output` та вкажіть відповідні файли в `analyze.py`.
Результати аналізу: `results/analysis.json` і
`results/*_test_predictions.json.gz`. `lr7/export_predictions.py` готує локально
`submission/test_predictions/` з прогнозами унікальних конфігурацій на 75 test
кадрах та `submission/manifest.json` з контрольними сумами. Ці файли містять
лише прогнози й назви конфігурацій; COCO ground truth, зображення, checkpoint,
локальні шляхи та проміжні маски до репозиторію не входять. У відкритому
репозиторії опубліковано ці 11 файлів прогнозів і маніфест із контрольними
сумами; однакова конфігурація `factor_weighted` вказана як псевдонім
`wbf_plus_factor`. Показник AP є
101-точковим COCO-подібним обчисленням із ЛР6, а не `pycocotools` COCOeval.
DOCX-звіт надається окремим файлом.
Для WBF та NMS використано до 150 найвпевненіших рамок на детектор і кадр.
Бутстреп повторно вибирає **кадри**; тест Мак-Немара порівнює правильність
бінарного рішення «на кадрі є контейнер» при фіксованих val-порогах.

## Просторовий фактор

У COCO-файлах TRUDI немає геоприв'язки, контурів будівель чи доріг. Тому
`lr7/segment_context.py` запускає окрему попередньо навчену
[SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)
з фіксованою ревізією `489d5cd81a0b59fab9b7ea758d3548ebe99677da`.
Вона дає грубу RGB-маску класу `road` (128×128) для кожного кадру. Відстань від
центра рамки до найближчого дорожнього пікселя задає просторовий фактор.
Якщо дороги не знайдено, відстань дорівнює діагоналі кадру. На val за mAP
добираються масштаб і вага зваженого середнього; додатково оцінюється
нормалізований добуток експертів. На 56/77 val і 53/75 test кадрах модель
позначила хоча б один піксель дороги. На val фактор трохи підвищив mAP, а на
test погіршив його. Маска походить з того самого RGB і не є незалежним GIS
джерелом; її точність за дорожніми GT-масками невідома, тому причинного
пояснення результату немає.

Для порівняння з незалежним просторовим джерелом `lr7/spatial_factor.py`
також приймає окремі покадрові анотації в координатах вихідного кадру:

```json
{
  "val": {"1": {"roads": [[[0, 100], [500, 100]]], "buildings": []}},
  "test": {"1": {"roads": [[[0, 100], [500, 100]]], "buildings": []}}
}
```

Для **кожного** val/test кадру потрібен хоча б один контур або полілінія.
За наявності файла запустіть `python lr7/analyze.py --spatial spatial.json`
з рештою шляхів до прогнозів. Правило близькості задає оцінку фактора,
яка поєднується з упевненістю WBF зваженим середнім і нормалізованим добутком.
Параметри добираються на val. Це евристична оцінка близькості, її не можна
називати відкаліброваною ймовірністю без окремої перевірки.

Кадри TRUDI переважно показують вантажні контейнери, тому результати не слід інтерпретувати як детекцію
спеціалізованих контейнерів для відходів. Розбиття взято з датасету; незалежність
географічних локацій цими COCO-файлами не підтверджується.

## Використання ШІ

Codex допоміг побудувати код навчання RetinaNet, WBF, розрахунку AP,
статистичних тестів і структуру документації. Метрики в `analysis.json` мають
походити лише з локального запуску; у звіті потрібно окремо вказати перевірки
та власні висновки здобувача. Код і методику слід переглянути перед захистом.
