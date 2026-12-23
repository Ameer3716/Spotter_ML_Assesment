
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
    audit,split,baselines,comp,holdout,pred,dev=(read(n) for n in
          ("audit","splits","baselines","model_comparison","holdout","prediction_checks","development_errors"))
    decisions=(ROOT/"docs"/"decisions.md").read_text(encoding="utf-8-sig")
    assert all(f"Step {i} |" in decisions for i in range(1,11))
    data=audit["inputs"]
    all_h,clean_h=holdout["scores"]["all"],holdout["scores"]["in_range"]
    picked=comp["chosen"]
    actual_day=pred["december_max_change_date"]
    d=setup()
    label(d,"Machine Learning Engineer assessment")
    d.add_heading("Spotter Freight Rate Prediction",0)
    caption(d,f"Ameer Sultan  |  {date.today().strftime('%d %B %Y')}")
    body(d,f"The model estimates a truckload's posted price in dollars. It uses Ridge to estimate log price per mile, then uses LightGBM to correct the remaining error. Full September and October holdout MAE was {dollars(all_h['mae'])}. In-range MAE was {dollars(clean_h['mae'])}. The model underestimated prices in that period, especially on long trips.")
    d.add_heading("Assessment requirements",2)
    table(d,["Requirement","Evidence","Status"],[
        ("Reproducible code and dependencies","One command rebuilds both CSVs. A separate command runs Spotter's scorer.","Local commit ready"),
        ("Validation rate for each ID",f"{pred['validation']['n']:,} finite, positive predictions in template order.","Scorer passed"),
        ("Split and official December chart","Time windows, metrics and scorer chart appear in this report.","Complete"),
        ("Accessible repository and camera-on video","Publish the repository and record the short walkthrough.","Pending delivery"),
    ],[2.05,3.43,1.45])
    d.add_heading("Data and corrections",2)
    train,valid=data["train_test"],data["validation"]
    body(d,f"Training had {train['shape'][0]:,} labeled loads from January to October. Validation had {valid['shape'][0]:,} input-only loads from November to December. The audits found no duplicate IDs. {len(audit['new_cities'])} cities in validation were absent from training and appeared on {audit['new_city_rows']:,} loads.")
    body(d,f"We took absolute weights for {train['numeric']['weight']['negative']} training and {valid['numeric']['weight']['negative']} validation rows. The fit median filled {train['missing']['weight']} and {valid['missing']['weight']} missing weights, with a flag. Same-date input medians filled {train['missing']['market_index']} training and {valid['missing']['market_index']} validation index values. We removed {pred['excluded_fit_rows']} suspect prices from final fitting and preserved every scoring and prediction row.")
    body(d,f"Price per mile fell as mileage increased. The rank correlation was {audit['rpm_distance_spearman']:.2f}. Equipment bands had different median prices per mile. That made both inputs useful for the baseline and final model.")

    page(d,"Data and validation","Why the quote signal was excluded")
    figure(d,REPORTS/"figures"/"01_quote_signal.png","Monthly plots show positive, negative and absent links between the quote signal and actual dollars per mile.")
    q=comp["quote_diagnostic"]
    caption(d,"The lines formed by most points flip direction across months and disappear in August. Each panel shows the Pearson correlation on all rows, including extreme prices.")
    body(d,f"The field often resembled the answer or its reverse. When the signal changed in August, an isolated Ridge test scored {dollars(q['without_quote']['in_range']['mae'])} in-range without it and {dollars(q['with_quote']['in_range']['mae'])} with it. The submission pipeline blocks the field and its derivatives. The validation file supplies inputs only, so its true relationship to price cannot be checked.")
    d.add_heading("Time split",2)
    table(d,["Window","Fit rows","Test rows"],[
        ("Jan to Apr fit, May to Jun test",f"{split['May to June']['fit']['rows']:,}",f"{split['May to June']['test']['rows']:,}"),
        ("Jan to Jun fit, Jul to Aug test",f"{split['July to August']['fit']['rows']:,}",f"{split['July to August']['test']['rows']:,}"),
        ("Jan to Aug fit, Sep to Oct final holdout",f"{split['September to October']['fit']['rows']:,}",f"{split['September to October']['test']['rows']:,}"),
    ],[4.25,1.34,1.34])
    body(d,"Two-month tests mirror the November and December forecast horizon. Each fit ends before its test begins. September and October were scored only after the model was frozen.")
    city=comp["hidden_city_scores"]
    body(d,f"The hidden-city test scored {split['Hidden cities']['test']['rows']:,} later trips for cities removed from fitting. In-range MAE was {dollars(city['with_geometry']['in_range']['mae'])} with geometry and {dollars(city['without_geometry']['in_range']['mae'])} without geometry.")

    page(d,"Model comparison","Choosing the model")
    body(d,"Features include road miles, log miles, equipment, corrected weight, a missing-weight flag, city identities, coordinate geometry, weekday and market index. Ridge learns a smooth distance curve and a linear market effect. LightGBM with Huber loss corrects residuals without taking market index directly, so the index keeps the linear behavior of the first stage.")
    rows=[]
    for name in ("Median RPM","Equipment and distance band","Ridge baseline"):
        rows.append((name,
              dollars(sum(v[name]["all"]["mae"] for v in baselines.values())/len(baselines)),
              dollars(sum(v[name]["in_range"]["mae"] for v in baselines.values())/len(baselines))))
    for family,nice in [("ridge","Ridge with tested feature sets"),("lgbm","LightGBM"),("xgb","XGBoost"),("cat","CatBoost"),("level","Ridge level plus LightGBM")]:
        best=min((r for r in comp["entries"] if r["config"]["family"]==family),key=lambda r:r["mean_clean_mae"])
        rows.append((nice,dollars(best["mean_full_mae"]),dollars(best["mean_clean_mae"])))
    table(d,["Best variant by family","All-row MAE","In-range MAE"],rows,[3.95,1.49,1.49])
    caption(d,"Mean MAE across the two development windows. In-range means an actual price of $1.20 to $4.00 per mile. The full score includes suspect prices.")
    body(d,f"The selected model beat the strongest baseline in both windows. It averaged {dollars(picked['mean_clean_mae'])} in-range and {dollars(picked['mean_full_mae'])} overall. Direct dollar targets did worse in the Ridge and LightGBM trials. The chosen model exponentiates the log price per mile and multiplies it by the road miles.")
    d.add_heading("Final holdout results",2)
    table(d,["Rows","MAE","RMSE","MAPE","Median APE","R squared"],[
        (f"{m['n']:,} {name}",dollars(m["mae"]),dollars(m["rmse"]),f"{m['mape']:.2f}%",f"{m['mdape']:.2f}%",f"{m['r2']:.4f}")
        for name,m in [("all",all_h),("in range",clean_h)]
    ],[1.54,1.06,1.06,1.02,1.18,1.07])
    short=holdout["breakouts"]["distance_band"]["Up to 350"]["in_range"]["mae"]
    long=holdout["breakouts"]["distance_band"]["Over 1500"]["in_range"]["mae"]
    body(d,f"In-range MAE rose from {dollars(short)} on loads up to 350 miles to {dollars(long)} above 1,500 miles. In-range predictions averaged {dollars(-clean_h['bias'])} below actual prices. All {holdout['worst']['outside_price_bounds']} largest holdout misses were outside the price filter. That does not explain the remaining underprediction.")

    page(d,"Predictions and delivery","December fixed lane")
    figure(d,ROOT/"scorer_results"/"candidate_december.png","Official December forecast for Lexington to Fort Wayne, with one model prediction per day.")
    caption(d,"Spotter's unchanged scorer drew this chart from the completed CSV. Weekday and the daily market index vary with date. All physical inputs stay fixed.")
    with_market,without_market=pred["december"],pred["december_without_index"]
    hist=pred["historical_comparable_lane"]
    body(d,f"The {with_market['n']} model predictions range from {dollars(with_market['min'])} to {dollars(with_market['max'])}. Removing market index gives {dollars(without_market['min'])} to {dollars(without_market['max'])}. The largest daily change is {dollars(pred['december_max_daily_change'])} on {actual_day}. Comparable training loads ranged from {dollars(hist['min'])} to {dollars(hist['max'])}.")
    d.add_heading("How to reproduce",2)
    body(d,"Set up Python using the README and place the supplied input files under data/. Run python src/train.py, then python src/check.py. The first command also writes reports/december_predictions.csv and reports/december_sensitivity.csv. Two clean-copy runs gave matching output hashes.")
    d.add_heading("Limits",2)
    body(d,"Training has no labeled November or December loads. The model uses validation input features for checks and daily market medians. It never fits on validation rows. It learns a weekday effect but assumes no holiday effect. Pricing drift, extreme labels and unseen routes can raise error. The scorer verifies the file structure and chart. Spotter alone measures the final accuracy.")
    d.save(ROOT/"docs"/"Submission_Report.docx")


if __name__ == "__main__":
    main()
