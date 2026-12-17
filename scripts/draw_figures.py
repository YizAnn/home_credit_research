"""Build two figures-in-one from the published aggregate H4 tables."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def read(name):
    with (root / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

gains = read("cumulative_gains")
cal = read("historical_calibration_bins")
models = {"GB02_D": ("Gradient boosting", "#00736a"),
          "LR02_D": ("Logistic regression", "#294e86"),
          "RF_D": ("Random forest", "#ac5628")}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 425" role="img" aria-labelledby="t d">',
       '<title id="t">Ranking and calibration on the historical holdout</title>',
       '<desc id="d">Three models on the same holdout. Gradient boosting captures about 36.52% of events at nominal 10% capacity. Calibration uses ten historical bins.</desc>',
       '<rect width="860" height="425" rx="12" fill="#f6f8fa"/>',
       '<g fill="#26343f" font-family="Arial, Helvetica, sans-serif">',
       '<text x="46" y="36" font-size="22" font-weight="bold">Ranking well is not the same as estimating probabilities well</text>']

def panel(x, title, x_label, y_label, limit, ticks):
    top, w, h = 98, 318, 232
    def point(a, b):
        return x + a / limit * w, top + h - b / limit * h
    svg.append(f'<text x="{x}" y="70" font-size="16" font-weight="bold">{title}</text>')
    svg.append(f'<text x="{x}" y="90" font-size="12">{y_label}</text>')
    for value in ticks:
        xt, yt = point(value, value)
        label = f"{value:.0%}"
        svg.append(f'<path d="M{x},{yt} h{w} M{xt},{top} v{h}" stroke="#dbe3ea" fill="none"/>')
        svg.append(f'<text x="{x-7}" y="{yt+4}" text-anchor="end" font-size="11">{label}</text>')
        svg.append(f'<text x="{xt}" y="{top+h+17}" text-anchor="middle" font-size="11">{label}</text>')
    x0,y0=point(0,0);x1,y1=point(limit,limit)
    svg.append(f'<path d="M{x0},{y0} L{x1},{y1}" fill="none" stroke="#657581" stroke-dasharray="4 4"/>')
    svg.append(f'<text x="{x+w/2}" y="{top+h+39}" text-anchor="middle" font-size="12">{x_label}</text>')
    return point

left = panel(58, "1. Cumulative gain", "Applications reviewed", "Positive events captured", 1, (0,.25,.5,.75,1))
right = panel(484, "2. Historical calibration", "Mean predicted probability", "Observed event rate", .40, (0,.1,.2,.3,.4))
for k, (label, color) in models.items():
    pairs = [(float(r["sample_fraction"]),float(r["captured_event_fraction"])) for r in gains if r["model"]==k]
    assert len(pairs)==101 and pairs[0]==(0,0) and pairs[-1]==(1,1)
    bins = [r for r in cal if r["model"]==k]
    assert len(bins)==10 and sum(int(r["n"]) for r in bins)==61503 and sum(int(r["events"]) for r in bins)==4965
    scores = [(float(r["mean_pred"]),float(r["observed"])) for r in bins]
    assert max(max(p) for p in scores)<=.40
    for points, coords in [(pairs,left),(scores,right)]:
        xy = [coords(x,y) for x,y in points]
        points_text = " ".join(f"{x:.2f},{y:.2f}" for x,y in xy)
        svg.append(f'<polyline points="{points_text}" fill="none" stroke="{color}" stroke-width="2.1"/>')
        if coords is right:
            for x,y in xy:
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
    if k=="GB02_D":
        a,b=pairs[10]
        assert abs(a-.10)<.00002 and round(b*100,2)==36.52
        x,y=left(a,b)
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#00736a" stroke="white"/>')
        svg.append(f'<text x="{x+10:.2f}" y="{y-11:.2f}" font-size="12">10% reviewed, 36.52% captured</text>')
for i,(label,color) in enumerate(models.values()):
    x=104+i*241
    svg.append(f'<line x1="{x}" y1="399" x2="{x+23}" y2="399" stroke="{color}" stroke-width="3"/>')
    svg.append(f'<text x="{x+30}" y="403" font-size="13">{label}</text>')
svg.append("</g></svg>")
(root / "figures/ranking-and-calibration.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
