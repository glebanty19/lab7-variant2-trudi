"""Build an evidence-linked Ukrainian DOCX draft from the local LR7 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT


LABELS = {"faster_rcnn": "Faster R-CNN (ЛР6)",
          "faster_native": "Faster R-CNN (native)",
          "retinanet": "RetinaNet", "union_nms": "Об'єднання + NMS",
          "wbf_two_faster": "WBF: два Faster R-CNN",
          "wbf": "WBF: три моделі", "stacking": "Стекінг",
          "wbf_plus_factor": "WBF + фактор (кращий)",
          "faster_plus_factor": "Faster R-CNN + фактор",
          "retina_plus_factor": "RetinaNet + фактор",
          "factor_weighted": "WBF + фактор, середнє",
          "factor_product": "WBF + фактор, добуток"}
REPOSITORY_URL = "https://github.com/glebanty19/lab7-variant2-trudi"


def add_external_link(paragraph, label, url):
    relationship_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(color)
    properties.append(underline)
    run.append(properties)
    text_element = OxmlElement("w:t")
    text_element.text = label
    run.append(text_element)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_caption(doc, text, *, before_table=False, new_page=False):
    paragraph = doc.add_paragraph(text)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.keep_with_next = before_table
    paragraph.paragraph_format.page_break_before = new_page
    return paragraph


def add_picture(doc, path, width):
    doc.add_picture(str(path), width=width)
    paragraph = doc.paragraphs[-1]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True


def add_table(doc, headers, rows, caption, *, new_page=False):
    add_caption(doc, caption, before_table=True, new_page=new_page)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, title in zip(table.rows[0].cells, headers):
        cell.text = title
    for row in rows:
        for cell, value in zip(table.add_row().cells, row):
            cell.text = str(value)
    for row in table.rows:
        row_properties = row._tr.get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.first_line_indent = Cm(0)
                paragraph.paragraph_format.space_after = Pt(0)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph()


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def plot_results(data, out):
    out.mkdir(parents=True, exist_ok=True)
    grid = data["wbf_validation_grid"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for overlap in sorted(set(row["match_iou"] for row in grid)):
        rows = [row for row in grid if row["match_iou"] == overlap]
        ax.scatter([row["weights"][2] for row in rows],
                   [row["val_mAP50_95"] for row in rows], s=65, label=f"IoU={overlap}")
    ax.set(xlabel="Вага RetinaNet у WBF", ylabel="Validation mAP50:95")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "wbf_weights.png", dpi=160)
    plt.close(fig)

    names = [name for name in ("faster_rcnn", "faster_native", "retinanet",
                               "wbf_two_faster", "union_nms", "wbf", "stacking",
                               "factor_weighted", "factor_product") if name in data["test"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([LABELS[name] for name in names],
           [data["test"][name]["mAP50_95"] for name in names])
    ax.set(ylabel="Test mAP50:95")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.scatter([1, 1, 1], [data["validation"][name]["mAP50_95"]
                           for name in ("faster_rcnn", "faster_native", "retinanet")],
               label="Окремі детектори", s=70)
    ax.scatter([2], [data["validation"]["wbf_two_faster"]["mAP50_95"]],
               label="WBF: два Faster R-CNN", s=70)
    ax.scatter([3], [data["validation"]["wbf"]["mAP50_95"]],
               label="WBF: три моделі", s=70)
    ax.set(xlim=(.7, 3.3), xticks=[1, 2, 3], xlabel="Кількість членів ансамблю",
           ylabel="Validation mAP50:95")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ensemble_size.png", dpi=160)
    plt.close(fig)

    spatial = data["spatial_factor"]
    if spatial["status"] == "evaluated":
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for scale in sorted({row["scale"] for row in spatial["validation_trials"]}):
            rows = sorted((row for row in spatial["validation_trials"]
                           if row["mode"] == "weighted" and row["scale"] == scale),
                          key=lambda row: row["weight"])
            ax.plot([row["weight"] for row in rows],
                    [row["val_mAP50_95"] for row in rows], marker="o",
                    label=f"Масштаб {scale}")
        ax.axhline(data["validation"]["wbf"]["mAP50_95"], color="black",
                   linestyle="--", label="WBF без фактора")
        ax.set(xlabel="Вага WBF у зваженому середньому",
               ylabel="Validation mAP50:95", xlim=(0, 1))
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "factor_weights.png", dpi=160)
        plt.close(fig)


def build(data, output, figures, history=None):
    plot_results(data, figures)
    training_plot = None
    if history and Path(history).exists():
        epochs = json.loads(Path(history).read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot([row["epoch"] for row in epochs],
                [row["val_mAP50_95"] for row in epochs], marker="o")
        ax.set(xlabel="Епоха", ylabel="Validation mAP50:95")
        ax.grid(alpha=.3)
        fig.tight_layout()
        training_plot = figures / "retinanet_training.png"
        fig.savefig(training_plot, dpi=160)
        plt.close(fig)
    doc = Document()
    section = doc.sections[0]
    # Page geometry and typography follow the supplied LR4 sample.
    section.page_width = Cm(21.59)
    section.page_height = Cm(27.94)
    section.top_margin = Cm(2.10)
    section.bottom_margin = Cm(2.08)
    section.left_margin = Cm(3.00)
    section.right_margin = Cm(1.15)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    def field_char(kind):
        run = header.add_run()
        run.font.size = Pt(12)
        field = OxmlElement("w:fldChar")
        field.set(qn("w:fldCharType"), kind)
        run._r.append(field)
    field_char("begin")
    instruction = header.add_run()
    instruction.font.size = Pt(12)
    text_element = OxmlElement("w:instrText")
    text_element.text = "PAGE"
    instruction._r.append(text_element)
    field_char("separate")
    header.add_run("1").font.size = Pt(12)
    field_char("end")
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Cm(1.5)
    normal.paragraph_format.line_spacing = 1.26
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.keep_together = True
    heading = doc.styles["Heading 1"]
    heading.font.name = "Times New Roman"
    heading.font.size = Pt(14)
    heading.font.bold = True
    heading.font.color.rgb = RGBColor(0, 0, 0)
    heading.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.paragraph_format.space_before = Pt(18)
    heading.paragraph_format.space_after = Pt(6)
    subheading = doc.styles["Heading 2"]
    subheading.font.name = "Times New Roman"
    subheading.font.size = Pt(14)
    subheading.font.bold = True
    subheading.font.color.rgb = RGBColor(0, 0, 0)
    subheading.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def title_line(text, *, size=None, bold=False, after=0):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.space_after = Pt(after)
        run = paragraph.add_run(text)
        run.bold = bold
        if size:
            run.font.size = Pt(size)
        return paragraph

    title_line("Хмельницький національний університет", after=17)
    title_line("Факультет інформаційних технологій")
    title_line("Кафедра комп’ютерних наук", after=30)
    title_line("ЛАБОРАТОРНА РОБОТА №7", size=16, bold=True, after=18)
    title_line("з дисципліни «Штучний інтелект для циркулярної економіки»", size=16)
    title_line("на тему «Ансамблева або двофакторна модель: детектування контейнерів TRUDI (варіант 2)»", size=16, after=24)
    for line in ("Виконав:", "студент групи КНм-26-1", "Бондар Глєб Ігорович"):
        paragraph = doc.add_paragraph()
        run = paragraph.add_run(line)
        if line.startswith("студент"):
            run.italic = True
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.left_indent = Cm(10)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for _ in range(6):
        doc.add_paragraph("")
    city = title_line("Хмельницький 2026")
    city.paragraph_format.space_before = Pt(55)

    purpose = doc.add_paragraph()
    purpose.paragraph_format.page_break_before = True
    purpose.add_run("Мета: ").bold = True
    purpose.add_run("побудувати й перевірити ансамбль детекторів контейнерів, "
                    "порівняти WBF, NMS і стекінг, оцінити просторовий фактор "
                    "та статистичну невизначеність результатів.")
    repository_paragraph = doc.add_paragraph()
    repository_paragraph.add_run("Код ЛР7 на GitHub: ")
    add_external_link(repository_paragraph, REPOSITORY_URL, REPOSITORY_URL)
    doc.add_heading("Завдання 1", 1)
    doc.add_paragraph("Побудувати ансамбль детекторів двох архітектур зі зваженим "
                      "злиттям рамок (WBF); порівняти окремі моделі, NMS і WBF, "
                      "залежність якості від кількості членів та їхню різноманітність.")
    doc.add_paragraph("Дані: офіційні підмножини TRUDI train/val/test: 231/77/75 кадрів і "
                      "2706/1561/1068 позитивних рамок. Клас container включає tank_container; "
                      "trailer вважається фоном. У TRUDI це переважно вантажні контейнери; "
                      "застосування до спеціальних контейнерів для відходів не доведено.")
    doc.add_paragraph("Кадрів з хоча б одним позитивним об'єктом: 111 у train, 37 у val, "
                      "29 у test; решта кадрів слугують негативними прикладами для "
                      "бінарного аналізу наявності контейнера.")
    doc.add_paragraph("Основна метрика — AP, усереднена за IoU 0,50–0,95 з кроком 0,05; "
                      "додатково AP@0,50 та F1 за порогом, обраним на val. Використано ту саму "
                      "101-точкову COCO-подібну реалізацію AP, що й у ЛР6. На test не добирали "
                      "параметри об'єднання чи пороги.")

    doc.add_heading("Архітектури та об'єднання", 2)
    doc.add_paragraph("Два Faster R-CNN ResNet50 FPN взято з ЛР6: модель із "
                      "масштабною аугментацією та модель із продовженням на рідній "
                      "деталізації. "
                      "RetinaNet ResNet50 FPN — одноетапний детектор з власною головою; сумісні "
                      "ваги backbone перенесено з ЛР6, після чого модель навчено на train. "
                      "Ансамбль має три члени двох архітектур, а частина початкових "
                      "ваг спільна.")
    doc.add_paragraph("Для RetinaNet перевірено повне донавчання й навчання лише нової голови. "
                      "За validation mAP у збереженому експерименті обрано модель із "
                      "зафіксованим backbone. Під час підсумкового інференсу "
                      "використано поріг виходу 0,001 і максимум 1000 рамок на кадр; "
                      "ці параметри перевірено на val до оцінювання test.")
    if training_plot is not None:
        add_picture(doc, training_plot, Cm(13))
        add_caption(doc, "Рисунок 1 – Validation mAP RetinaNet за епохами")
    choice = data["wbf_selection"]
    doc.add_paragraph(f"Для WBF трьох моделей на val обрано ваги "
                      f"{', '.join(fmt(w,2) for w in choice['weights'])} "
                      f"(масштабна аугментація / native / RetinaNet) та поріг "
                      f"групування IoU {fmt(choice['match_iou'],2)}. Блоки злиття "
                      "містять максимум одну рамку від кожного детектора; координати усереднено "
                      "з вагами confidence × вага моделі, після чого застосовано NMS. "
                      "Для контролю вартості об'єднуються до 150 найвпевненіших рамок "
                      "від кожного члена на кадр. NMS по "
                      "об'єднаних рамках служить жорсткою схемою відбору.")
    add_picture(doc, figures / "wbf_weights.png", Cm(15.5))
    add_caption(doc, "Рисунок 2 – Добір ваги WBF на validation")
    add_picture(doc, figures / "ensemble_size.png", Cm(13))
    add_caption(doc, "Рисунок 3 – Якість одного, двох і трьох детекторів на validation")
    div = data["diversity_validation"]
    doc.add_paragraph(f"Різноманітність на {div['gt_count']} validation-об'єктах за IoU≥0,5: "
                      f"частка незбіжних влучань {fmt(div['disagreement_fraction'])}; "
                      f"обидва влучили {div['both_hit']}, обидва пропустили {div['both_miss']}, "
                      f"лише Faster R-CNN {div['first_only']}, лише RetinaNet "
                      f"{div['second_only']}. Пороги кожного детектора вибрано за val F1.")
    pair_rows = []
    for names, item in data["diversity_validation_pairwise"].items():
        pair_rows.append([names.replace("_vs_", " / "),
                          fmt(item["disagreement_fraction"]), item["both_miss"]])
    add_table(doc, ["Пара моделей", "Частка незбіжних GT", "Спільні пропуски"],
              pair_rows, "Таблиця 1.1 – Різноманітність детекторів на validation")
    doc.add_heading("Завдання 2", 1)
    doc.add_paragraph("Реалізувати стекінг на відкладених прогнозах членів ансамблю та порівняти його з WBF.")
    stack = data["stacking"]
    doc.add_paragraph(f"Логістичний стекер навчено на {stack['proposals']} WBF-кандидатах "
                      f"із validation, з яких {stack['positive']} перекривають GT при IoU≥0,5. "
                      "Ознаки — впевненість кожного члена у кластері. Його validation-оцінка "
                      "є внутрішньовибірковою, тому для вибору найкращої конфігурації її не "
                      "використано. Навчання стекера на train-прогнозах базових моделей "
                      "створило б витік їхнього перенавчання.")

    doc.add_heading("Завдання 3", 1)
    doc.add_paragraph("Додати просторовий фактор відстані до дороги або будівлі й порівняти зважене середнє з добутком експертів.")
    spatial = data["spatial_factor"]
    if spatial["status"] == "evaluated":
        selected = spatial["selected"]
        source = spatial["source"]
        if source["type"] == "RGB semantic segmentation proxy":
            doc.add_paragraph(
                "На всіх кадрах val/test окрема попередньо навчена SegFormer-B0 "
                f"({source['model']}, ревізія {source['revision'][:12]}) побудувала "
                f"семантичні маски класу «дорога» розміром {source['mask_width']}×"
                f"{source['mask_height']}. Дорога виявлена на {spatial['coverage_val']} "
                f"із {data['validation']['wbf']['images']} val та "
                f"{spatial['coverage_test']} із {data['test']['wbf']['images']} test "
                "кадрів. Відстань від центра рамки до найближчого пікселя дороги "
                "перераховано в координати вихідного кадру. За відсутності дороги "
                "відстань дорівнює діагоналі кадру. Маска є RGB-проксі, а не "
                "незалежним GIS-шаром; істинну якість дорожньої сегментації "
                "окремо не виміряно.")
        else:
            doc.add_paragraph("Відстань від центра рамки до дороги або будівлі "
                              "отримано з окремих покадрових анотацій у пікселях.")
        selection = (f"зважене середнє з вагою WBF {fmt(selected['weight'],2)}"
                     if selected["mode"] == "weighted" else "добуток експертів")
        doc.add_paragraph(
            "Оцінка близькості exp(−d/s) поєднується з упевненістю WBF "
            "зваженим середнім або нормалізованим добутком експертів із "
            "згладжуванням. Параметри добирали тільки на val за mAP50:95. "
            f"Вибрано {selection} і масштаб {selected['scale']}. "
            "Оцінка близькості не калібрована як імовірність; для добутку "
            "експертів припущення незалежності джерел не підтверджено.")
        factor_rows = []
        for name in ("wbf", "factor_weighted", "factor_product"):
            factor_rows.append([LABELS[name], fmt(data["validation"][name]["mAP50_95"]),
                                fmt(data["test"][name]["mAP50_95"]),
                                fmt(data["test"][name]["AP50"])])
        add_table(doc, ["Схема", "Val mAP", "Test mAP", "Test AP50"], factor_rows,
                  "Таблиця 3.1 – Порівняння схем двофакторної моделі")
        add_picture(doc, figures / "factor_weights.png", Cm(14))
        add_caption(doc, "Рисунок 4 – Добір ваги просторового фактора на validation")
        weighted = data["test"]["factor_weighted"]["mAP50_95"]
        product = data["test"]["factor_product"]["mAP50_95"]
        visual = data["test"]["wbf"]["mAP50_95"]
        doc.add_paragraph(
            f"На test візуальний WBF має mAP {fmt(visual)}, зважена схема — "
            f"{fmt(weighted)}, добуток експертів — {fmt(product)}. "
            + ("Валідаційний приріст фактора не перенісся на test. "
               if weighted < visual else
               "Зважена схема зберегла перевагу на test. ")
            + "Причини, що потребують окремої перевірки: пропуски й помилки "
              "семантичної маски та спільне RGB-джерело двох оцінок.")
    else:
        doc.add_paragraph("У доступних COCO-анотаціях TRUDI немає геоприв'язки, контурів "
                          "будівель чи доріг. Тому двофакторну модель не оцінювали; "
                          "просторові числа не домислювали. Код приймає окремі покадрові "
                          "полілінії доріг і полігони будівель у координатах кадру, перевіряє "
                          "повноту val/test та після отримання даних добирає вагу лише на val.")

    doc.add_heading("Завдання 4", 1)
    doc.add_paragraph("Провести абляцію та оцінити різницю з базовою моделлю парним бутстрепом і тестом Мак-Немара.")
    rows = []
    for name, item in data["test"].items():
        rows.append([LABELS.get(name, name), fmt(data["validation"].get(
                     "stacking_in_sample" if name == "stacking" else name, {}).get("mAP50_95")),
                     fmt(item["AP50"]), fmt(item["mAP50_95"]),
                     fmt(item["operating_point"]["f1"]),
                     fmt(item["threshold"], 2)])
    add_table(doc, ["Конфігурація", "Val mAP*", "Test AP50", "Test mAP", "Test F1", "Поріг"],
              rows, "Таблиця 4.1 – Абляція ансамблю на test")
    doc.add_paragraph("* Для стекінгу Val mAP внутрішньовибіркова і наведена лише описово. "
                      "Усі інші val-метрики отримано на прогнозах відкладеної підмножини.")
    add_picture(doc, figures / "ablation.png", Cm(15.5))
    add_caption(doc, "Рисунок 5 – Порівняння архітектур і схем об'єднання на test")
    doc.add_paragraph("На test об'єднання через NMS має трохи вищий mAP за WBF, але "
                      "WBF було обрано за validation; міняти метод за test-результатом "
                      "було б порушенням протоколу.")
    class_rows = []
    for name, item in data["test"].items():
        classes = item["subclass_recall_at_threshold"]
        class_rows.append([LABELS.get(name, name),
                           fmt(classes["container"]["recall"]),
                           fmt(classes["tank_container"]["recall"])])
    add_table(doc, ["Конфігурація", "Recall container", "Recall tank_container"],
              class_rows, "Таблиця 4.2 – Повнота за підкласами контейнерів")
    doc.add_paragraph("Підкласи оцінено окремо за recall зі спільного детектора; "
                      "окрему AP для них обчислювати некоректно, бо модель навчена на одному "
                      "об'єднаному класі.")
    if spatial["status"] == "evaluated":
        base_cls = data["test"]["wbf"]["subclass_recall_at_threshold"]
        factor_cls = data["test"]["wbf_plus_factor"]["subclass_recall_at_threshold"]
        doc.add_paragraph(
            "Вплив фактора за підкласами при val-порогах: recall container "
            f"{fmt(base_cls['container']['recall'])} → "
            f"{fmt(factor_cls['container']['recall'])}, tank_container "
            f"{fmt(base_cls['tank_container']['recall'])} → "
            f"{fmt(factor_cls['tank_container']['recall'])}. "
            "Це порівняння описове, оскільки сегментацію дороги не оцінено "
            "за незалежною розміткою.")

    doc.add_heading("Статистична перевірка", 2)
    comparison = data["comparison_with_lr6_baseline"]
    boot = comparison["paired_bootstrap_mAP50_95"]
    mc = comparison["mcnemar"]
    doc.add_paragraph(f"Найкращу за val mAP конфігурацію ({LABELS.get(comparison['configuration'], comparison['configuration'])}) "
                      f"порівняно з базовою ЛР6. Різниця test mAP = {fmt(boot['delta'],4)}, "
                      f"95% парний бутстреп за {boot['replicates']} перевибірками кадрів: "
                      f"[{fmt(boot['ci95'][0],4)}; {fmt(boot['ci95'][1],4)}]. "
                      "Інтервал характеризує мінливість на кадрах доступного test, "
                      "але не доводить незалежності географічних локацій.")
    doc.add_paragraph(f"Окремі 95% інтервали mAP на тих самих перевибірках: "
                      f"комбінована [{fmt(boot['ci95_combined'][0],4)}; "
                      f"{fmt(boot['ci95_combined'][1],4)}], Faster R-CNN "
                      f"[{fmt(boot['ci95_baseline'][0],4)}; "
                      f"{fmt(boot['ci95_baseline'][1],4)}].")
    includes_zero = boot["ci95"][0] <= 0 <= boot["ci95"][1]
    doc.add_paragraph("95% інтервал " + ("містить нуль: статистично переконливого приросту mAP не встановлено."
                      if includes_zero else "не містить нуля: на цих кадрах відмінність mAP статистично відчутна."))
    doc.add_paragraph(f"Тест Мак-Немара для правильності бінарного рішення "
                      f"«на кадрі є контейнер» при val-порогах: тільки комбінована модель — "
                      f"{mc['combined_only']} кадрів, тільки базова — {mc['baseline_only']}; "
                      f"точне p = {fmt(mc['p_exact'],4)} (n={mc['images']}). "
                      "Цей тест стосується лише зазначеної бінарної події, а не mAP.")
    doc.add_heading("Завдання 5", 1)
    doc.add_paragraph("Проаналізувати узгоджені й неузгоджені помилки, ціну об'єднання та оновити паспорт експерименту.")
    test_div = data["diversity_test"]
    doc.add_paragraph(f"На test обидва детектори пропустили {test_div['both_miss']} "
                      f"з {test_div['gt_count']} об'єктів; неузгоджені влучання — "
                      f"{test_div['first_only']} лише Faster R-CNN і "
                      f"{test_div['second_only']} лише RetinaNet. Велика частка "
                      "спільних пропусків обмежує потенційний виграш ансамблю.")

    doc.add_heading("Обчислювальна ціна й паспорт експерименту", 2)
    cost = data["cost"]
    doc.add_paragraph(f"Злиття WBF усіх {data['test']['wbf']['images']} test-кадрів "
                      f"зайняло {fmt(cost['wbf_test_seconds'],2)} с CPU; повторний прогін "
                      f"Faster R-CNN з обчисленням метрики — "
                      f"{fmt(cost['faster_rcnn_inference_seconds'],2)} с, "
                      f"Faster R-CNN native — {fmt(cost['faster_native_inference_seconds'],2)} с, "
                      f"RetinaNet — {fmt(cost['retinanet_inference_seconds'],2)} с. "
                      "Ці виміри залежать від поточного обладнання та включають "
                      "оцінювання, тому не є чистою latency моделі.")
    doc.add_paragraph(f"Розмір checkpoint: Faster R-CNN "
                      f"{fmt(cost['faster_rcnn_checkpoint_mb'],1)} МіБ, native "
                      f"{fmt(cost['faster_native_checkpoint_mb'],1)} МіБ, RetinaNet "
                      f"{fmt(cost['retinanet_checkpoint_mb'],1)} МіБ; пік виділеної "
                      f"GPU-пам'яті під час інференсу: Faster R-CNN "
                      f"{fmt(cost['faster_rcnn_peak_gpu_allocated_mb'],1)} МіБ, native "
                      f"{fmt(cost['faster_native_peak_gpu_allocated_mb'],1)} МіБ, RetinaNet "
                      f"{fmt(cost['retinanet_peak_gpu_allocated_mb'],1)} МіБ.")
    if spatial["status"] == "evaluated" and "elapsed_seconds" in spatial["source"]:
        doc.add_paragraph(
            "Побудова масок дороги для всіх val/test кадрів окремою моделлю "
            f"зайняла {fmt(spatial['source']['elapsed_seconds'],1)} с; "
            f"пік GPU-пам'яті {fmt(spatial['source']['peak_gpu_allocated_mib'],1)} МіБ. "
            "Це додаткова вартість просторового фактора.")
    if history and Path(history).exists():
        epochs = json.loads(Path(history).read_text(encoding="utf-8"))
        total_seconds = sum(row["elapsed_seconds"] for row in epochs)
        doc.add_paragraph(f"За журналом поточного запуску навчання RetinaNet "
                          f"тривало {fmt(total_seconds/60,1)} хв на {len(epochs)} епох.")
    add_table(doc, ["Позиція", "Зафіксоване рішення"], [
        ["Гіпотеза", "Два архітектурно різні детектори дають доповнювальні рамки"],
        ["Дані", "TRUDI train/val/test, ціль container + tank_container"],
        ["Вибір моделі", "Validation mAP50:95; test використано один раз"],
        ["Другий фактор", ("RGB-маска дороги SegFormer; піксельна відстань"
                             if spatial["status"] == "evaluated" else spatial["status"])],
        ["Статистика", "Парний бутстреп mAP за кадрами, Мак-Немар за подією на кадрі"],
        ["Обмеження", "Немає підтвердження географічної незалежності, точності маски дороги та калібрування фактора"]
    ], "Таблиця 5.1 – Оновлений паспорт експерименту")

    doc.add_heading("Використання інструментів ШІ", 1)
    ai = doc.add_paragraph(
        "OpenAI Codex використано для консультацій, чернетки коду й звіту. "
        "Запити: виконати ЛР7 (варіант 2) на TRUDI з моделями ЛР6; оформити "
        "звіт за зразком ЛР4; додати репозиторій і test-прогнози. Пропозиції "
        "стосувалися RetinaNet, WBF, стекінгу, фактора дороги та бутстрепу. "
        "Їх перевірено локальним запуском на train/val/test, п'ятьма тестами "
        "й експортом DOCX з Word. Здобувач уточнив стилі, чорні заголовки й "
        "мінімальний склад відкритого репозиторію. За результатами запуску "
        "приріст від фактора на test не підтверджено. Перед захистом здобувач "
        "має особисто перевірити та пояснити код і висновки.")
    ai.paragraph_format.line_spacing = 1.05
    ai.paragraph_format.space_after = Pt(2)

    doc.add_heading("Відповіді на контрольні питання", 1)
    answers = [
        "1. Усереднення зменшує некорельовану частину дисперсії; за кореляції ρ лишається ρσ² + (1−ρ)σ²/M.",
        "2. Беггінг — навчання на бутстреп-вибірках; різноманітність також дають архітектури, зерна й аугментації.",
        "3. М'яке голосування усереднює ймовірності, жорстке — класи, зважене — оцінки з вагами; рамки об'єднують WBF або NMS.",
        "4. Стекінг навчає метамодель на відкладених прогнозах, щоб не засвоїти перенавчання базових моделей.",
        "5. Двофакторна модель поєднує візуальну оцінку з іншою ознакою; тут відстань до дороги отримано з окремої семантичної моделі. Інші можливі джерела — GIS, сенсорний канал, попередня дата або метадані майданчика.",
        "6. Середнє плавно змішує оцінки; добуток підсилює згоду експертів і чутливий до некаліброваних нулів та порушення умовної незалежності. Наш фактор походить з того ж RGB, тому незалежність не доведена.",
        "7. Вагу добирають на validation, щоб test залишився незалежною оцінкою.",
        "8. Абляція вилучає один компонент за раз при фіксованих даних і протоколі; типова помилка — одночасно міняти навчання й вибірку.",
        "9. ROC-AUC інтегрує TPR за FPR; PR-AUC краще показує якість при рідкісному позитивному класі.",
        "10. Метрики за класами виявляють втрати для рідкісних класів, а просторовий поділ зменшує витік сцени.",
        "11. Парний бутстреп повторно вибирає однакові test-кадри для двох моделей; Мак-Немар рахує незбіжні бінарні результати.",
        "12. У демонстрації методички фактор доповнював помилки мереж; у TRUDI цей ефект перевірено за val/test, але якість RGB-маски дороги без незалежної розмітки невідома.",
    ]
    for answer in answers:
        paragraph = doc.add_paragraph(answer)
        paragraph.paragraph_format.line_spacing = 1.05
        paragraph.paragraph_format.space_after = Pt(2)
    doc.add_heading("Висновок", 1)
    best_name = comparison["configuration"]
    baseline = data["test"]["faster_rcnn"]["mAP50_95"]
    candidate = data["test"][best_name]["mAP50_95"]
    doc.add_paragraph(f"Обрана за validation схема {LABELS.get(best_name, best_name)} "
                      f"на test отримала mAP50:95={fmt(candidate)} проти {fmt(baseline)} "
                      "у Faster R-CNN ЛР6. Різницю й статистичну невизначеність наведено "
                      "вище. Двофакторний експеримент з RGB-маскою дороги "
                      "проведено; для висновку про незалежний GIS-фактор потрібні "
                      "окремі геопросторові анотації.")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis.json"))
    parser.add_argument("--output", type=Path, default=Path("Лаб7_Бондар_звіт.docx"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--history", type=Path, default=Path("runs/retinanet_head/history.json"))
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text(encoding="utf-8"))
    build(data, args.output, args.figures, args.history)
    print(args.output)


if __name__ == "__main__":
    main()
