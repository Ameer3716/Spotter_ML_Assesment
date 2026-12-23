
"""Build the reviewer DOCX from recorded, verified experiment outputs."""
from datetime import date
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
INK = "172B3C"
TEAL = "135867"
MUTED = "496273"


def read(name):
    return json.loads((REPORTS/f"{name}.json").read_text(encoding="utf-8"))


def dollars(val):
    return f"\x24{val:,.2f}"


def tone(run, hex_value):
    run.font.color.rgb=RGBColor.from_string(hex_value)


def setup():
    d=Document()
    d.core_properties.author="Ameer Sultan"
    d.core_properties.title="Spotter Freight Rate Prediction"
    d.core_properties.subject="Machine Learning Engineer assessment"
    section=d.sections[0]
    section.page_width,section.page_height=Inches(8.5),Inches(11)
    section.left_margin=section.right_margin=Inches(.77)
    section.top_margin,section.bottom_margin=Inches(.68),Inches(.67)
    normal=d.styles["Normal"]
    normal.font.name="Calibri"
    normal.font.size=Pt(10.7)
    normal.font.color.rgb=RGBColor.from_string(INK)
    normal.paragraph_format.space_after=Pt(7)
    normal.paragraph_format.line_spacing=1.13
    for name,size,color in [("Title",28,"000000"),("Heading 1",20,INK),("Heading 2",13,TEAL)]:
        style=d.styles[name]
        style.font.name="Calibri"
        style.font.size=Pt(size)
        style.font.bold=True
        style.font.color.rgb=RGBColor.from_string(color)
        style.paragraph_format.space_after=Pt(6)
        style.paragraph_format.space_before=Pt(10 if name=="Heading 2" else 0)
    title_props=d.styles["Title"].element.get_or_add_pPr()
    for existing in title_props.findall(qn("w:pBdr")):
        title_props.remove(existing)
    border=OxmlElement("w:pBdr")
    for side in ("top","left","bottom","right","between","bar"):
        edge=OxmlElement(f"w:{side}")
        edge.set(qn("w:val"),"nil")
        border.append(edge)
    title_props.append(border)
    return d


def label(d,text):
    p=d.add_paragraph()
    p.paragraph_format.space_after=Pt(5)
    r=p.add_run(text.upper())
    r.font.size=Pt(9)
    r.bold=True
    tone(r,TEAL)


def body(d,text):
    return d.add_paragraph(text)


def caption(d,text):
    p=body(d,text)
    p.paragraph_format.space_after=Pt(9)
    for r in p.runs:
        r.font.size=Pt(9)
        tone(r,MUTED)


def table(d, headings, values, widths):
    t=d.add_table(rows=0,cols=len(headings))
    t.autofit=False
    for col,width in zip(t.columns,widths,strict=True):
        col.width=Inches(width)
    for index,row in enumerate([headings,*values]):
        cells=t.add_row().cells
        trpr=t.rows[-1]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        for cell,value,width in zip(cells,row,widths,strict=True):
            cell.width=Inches(width)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shd=OxmlElement("w:shd")
            shd.set(qn("w:fill"),TEAL if index==0 else ("EEF5F6" if index%2 else "F7FAFB"))
            cell._tc.get_or_add_tcPr().append(shd)
            p=cell.paragraphs[0]
            p.paragraph_format.space_before=p.paragraph_format.space_after=Pt(4)
            p.paragraph_format.line_spacing=1.05
            r=p.add_run(str(value))
            r.font.size=Pt(9.7)
            r.bold=index==0
            tone(r,"FFFFFF" if index==0 else INK)


def figure(d,path,desc):
    shape=d.add_picture(str(path),width=Inches(6.88))
    shape._inline.docPr.set("descr",desc)


def page(d,label_text,title):
    d.add_page_break()
    label(d,label_text)
    d.add_heading(title,level=1)



def main():
    audit, trend, september, original, pred = (read(n) for n in
        ("audit","trend_comparison","revised_september_october","holdout","prediction_checks"))
    decisions=(ROOT/"docs"/"decisions.md").read_text(encoding="utf-8-sig")
    assert "Price level revision" in decisions
    data=audit["inputs"]
    all_h, clean_h = september["scores"]["all"], september["scores"]["in_range"]
    baseline = trend["averages"]["Current"]["all"]
    selected = trend["averages"][trend["selected"]]["all"]
    d=setup()
    label(d,"Machine Learning Engineer assessment")
    d.add_heading("Spotter Freight Rate Prediction",0)
    caption(d,f"Ameer Sultan  |  {date.today().strftime('%d %B %Y')}")
    body(d,f"The revised model separates a daily price level from the effects of an individual load. It averaged {dollars(selected['mae'])} full-window MAE across six rolling tests, versus {dollars(baseline['mae'])} for the original model. On September and October, revised MAE was {dollars(all_h['mae'])}. Those months influenced the revision and model selection, so this is a retrospective score.")
    d.add_heading("Assessment requirements",2)
    table(d,["Requirement","Evidence","Status"],[
        ("Reproducible code and dependencies","One command rebuilds both CSVs. A separate command runs the original scorer.","Reproduced"),
        ("Validation rate for each ID",f"{pred['validation']['n']:,} finite, positive predictions in template order.","Scorer passed"),
        ("Time split and December chart","Comparison windows, error metrics and the official chart are in this report.","Complete"),
    ],[2.05,3.43,1.45])
    d.add_heading("Data and corrections",2)
    train,valid=data["train_test"],data["validation"]
    body(d,f"Training had {train['shape'][0]:,} labeled loads from January to October. Validation had {valid['shape'][0]:,} input-only loads from November to December. The audits found no duplicate IDs. {len(audit['new_cities'])} new cities appeared on {audit['new_city_rows']:,} validation loads.")
    body(d,f"We took absolute weights for {train['numeric']['weight']['negative']} training and {valid['numeric']['weight']['negative']} validation rows. Fit medians filled missing weights and we kept a missing flag. Same-day input medians filled missing market values. We excluded {pred['excluded_fit_rows']} suspect prices from final fitting and kept every scoring and prediction row.")
    body(d,f"Price per mile fell as mileage increased. The rank correlation was {audit['rpm_distance_spearman']:.2f}. Equipment bands also had different median prices per mile, so the model uses both mileage and equipment.")

    page(d,"Data and validation","The quote signal changed meaning")
    figure(d,REPORTS/"figures"/"01_quote_signal.png","Monthly quote signal plots limited to actual prices between 1.20 and 4.00 dollars per mile.")
    informative=[abs(v["distance_spearman"]) for v in audit["quote_by_month"].values()
                 if abs(v["in_range_rpm_correlation"])>.75]
    distance=audit["validation_quote_distance_by_month"]
    caption(d,"Only actual prices from $1.20 to $4.00 per mile appear in the panels. Price per mile r is Pearson correlation on those rows. Road miles rho is Spearman correlation using the full month.")
    body(d,f"The signal followed actual price per mile or its reverse during the informative months. The absolute road-mile rank correlations ranged from {min(informative):.2f} to {max(informative):.2f}, with the direction reversing across months. In the input-only validation file, road-mile correlations were {distance['2025-11']:+.2f} in November and {distance['2025-12']:+.2f} in December. Actual prices are unavailable there. The forecast uses neither the quote signal nor its derivatives.")
    d.add_heading("What the time tests can tell us",2)
    body(d,"The first model was checked on September and October before the price trend revision. This revision began after seeing its underprediction. We fit before the first of April, May, June, July, August and September, then test the next two calendar months. These windows overlap. September and October now inform model selection and are no longer an untouched holdout.")
    body(d,"All three versions use the same labeled fit and test rows for each window. Model selection uses the mean of the six full-window MAEs, giving each window equal weight. Bias is predicted price minus actual price. Negative bias means the model priced loads too low.")

    page(d,"Revised model comparison","Adding a price trend")
    body(d,"The original estimates the log price per mile with Ridge and corrects the remaining error with LightGBM. Version A adds elapsed days to Ridge only. Version B fits a linear daily level to median residuals using elapsed days and the daily median market index, then fits LightGBM to the remaining error for individual loads. The stages alternate. The second model sees load and route features only.")
    labels=["Current","Ridge days","Daily alternating"]
    groups={}
    for row in trend["windows"]:
        groups.setdefault(row["window"],{})[row["model"]]=row["scores"]["all"]
    def cell(values):
        return f"{dollars(values['mae'])} / {values['bias']:+.2f}"
    rows=[(window,*[cell(vals[label]) for label in labels]) for window,vals in groups.items()]
    rows.append(("Mean",*[cell(trend["averages"][label]["all"]) for label in labels]))
    table(d,["Test window","Original","A  Ridge days","B  Daily level"],rows,[1.56,1.79,1.79,1.79])
    caption(d,"Cells show MAE in dollars followed by signed bias in dollars. The mean is unweighted across windows.")
    july=groups["Jul to Aug"]
    body(d,f"We chose version B by average MAE. Both versions were worse in July and August. The MAE there was {dollars(july['Current']['mae'])} for the original, {dollars(july['Ridge days']['mae'])} for A, and {dollars(july['Daily alternating']['mae'])} for B. Both trend versions overpredicted in that window.")
    figure(d,REPORTS/"figures"/"08_trend_comparison.png","Six-window comparison of full-row dollar error and signed bias for all three models.")

    page(d,"Results and delivery","Retrospective results and December")
    table(d,["Sep to Oct","MAE","RMSE","MAPE","Median APE","Bias"],[
        ("Original full",dollars(original["scores"]["all"]["mae"]),dollars(original["scores"]["all"]["rmse"]),
         f"{original['scores']['all']['mape']:.2f}%",f"{original['scores']['all']['mdape']:.2f}%",dollars(original["scores"]["all"]["bias"])),
        ("Revised full",dollars(all_h["mae"]),dollars(all_h["rmse"]),f"{all_h['mape']:.2f}%",f"{all_h['mdape']:.2f}%",dollars(all_h["bias"])),
        ("Revised in range",dollars(clean_h["mae"]),dollars(clean_h["rmse"]),f"{clean_h['mape']:.2f}%",f"{clean_h['mdape']:.2f}%",dollars(clean_h["bias"])),
    ],[1.54,1.06,1.06,1.02,1.18,1.07])
    short=september["breakouts"]["distance_band"]["Up to 350"]["in_range"]["mae"]
    long=september["breakouts"]["distance_band"]["Over 1500"]["in_range"]["mae"]
    body(d,f"The revised September and October results are retrospective. In-range MAE was {dollars(short)} up to 350 miles and {dollars(long)} above 1,500 miles. All {september['worst']['outside_price_bounds']} largest misses were outside the price bounds.")
    d.add_heading("Official December chart",2)
    figure(d,ROOT/"scorer_results"/"candidate_december.png","Official December forecast for the fixed Lexington to Fort Wayne load.")
    main_range,alt,hist=pred["december"],pred["december_without_index"],pred["historical_comparable_lane"]
    body(d,f"For the fixed load, predicted prices were {dollars(main_range['min'])} to {dollars(main_range['max'])}. Without market index they were {dollars(alt['min'])} to {dollars(alt['max'])}. Comparable labeled loads ranged from {dollars(hist['min'])} to {dollars(hist['max'])}. Elapsed days and daily index explain the changes. The model has no explicit weekday or holiday term.")
    d.add_heading("Reproduce and interpret",2)
    body(d,"Install the pinned requirements and place the Spotter inputs under data/. Run python src/train.py, then python src/check.py. The model uses validation inputs for checks and daily market medians. All fitting uses labeled training only. A linear trend may miss a market reversal. The scorer reports format acceptance, and only Spotter can score the unseen prices.")
    d.save(ROOT/"docs"/"Submission_Report.docx")


if __name__ == "__main__":
    main()
