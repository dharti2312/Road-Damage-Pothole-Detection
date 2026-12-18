from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

def make_pdf(row):
    buff = BytesIO()
    doc = SimpleDocTemplate(buff, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph("Smart Road Intelligence – Inspection Report", styles["Title"]), Spacer(1,18)]
    data = [["Field","Value"]]
    for key in ["id","created_at","filename","input_type","road_type","location","damage_type","severity","notes","ai_detection_count"]:
        data.append([key.replace("_"," ").title(), str(row.get(key,""))])
    table = Table(data, colWidths=[150,350])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f4e79")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.5,colors.grey),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("PADDING",(0,0),(-1,-1),8)
    ]))
    story.append(table)
    doc.build(story)
    return buff.getvalue()
