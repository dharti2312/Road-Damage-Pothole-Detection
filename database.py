import sqlite3
import pandas as pd
from pathlib import Path

DB = Path(__file__).parent / "data" / "road_intelligence.db"
DB.parent.mkdir(exist_ok=True)

DEFAULT_ROADS = ["Highway", "City Road", "Village Road", "Expressway", "Residential Road", "Industrial Road"]
DEFAULT_DAMAGES = ["Pothole", "Longitudinal Crack", "Transverse Crack", "Alligator Crack", "Surface Deterioration", "Rutting"]

def connect():
    return sqlite3.connect(DB)

def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, filename TEXT, input_type TEXT,
            road_type TEXT, location TEXT, damage_type TEXT, severity TEXT, notes TEXT, ai_detection_count INTEGER
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT, category_type TEXT, name TEXT,
            UNIQUE(category_type, name)
        )""")
        for name in DEFAULT_ROADS:
            con.execute("INSERT OR IGNORE INTO categories(category_type,name) VALUES('road',?)",(name,))
        for name in DEFAULT_DAMAGES:
            con.execute("INSERT OR IGNORE INTO categories(category_type,name) VALUES('damage',?)",(name,))

def add_category(category_type, name):
    with connect() as con:
        con.execute("INSERT OR IGNORE INTO categories(category_type,name) VALUES(?,?)",(category_type,name))

def get_categories(category_type):
    with connect() as con:
        rows = con.execute("SELECT name FROM categories WHERE category_type=? ORDER BY name",(category_type,)).fetchall()
    return [r[0] for r in rows]

def add_inspection(filename, input_type, road_type, location, damage_type, severity, notes, ai_count):
    from datetime import datetime
    with connect() as con:
        con.execute("""INSERT INTO inspections(created_at,filename,input_type,road_type,location,damage_type,severity,notes,ai_detection_count)
        VALUES(?,?,?,?,?,?,?,?,?)""",(datetime.now().isoformat(timespec="seconds"),filename,input_type,road_type,location,damage_type,severity,notes,ai_count))

def get_inspections():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM inspections ORDER BY id DESC", con)

def get_stats():
    df = get_inspections()
    if df.empty:
        return {"total":0,"urgent":0}
    return {"total":len(df),"urgent":int(df["severity"].isin(["High","Critical"]).sum())}
