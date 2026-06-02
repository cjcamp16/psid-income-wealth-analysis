import pandas as pd
import os
import json

# Load the dataset
data_path = os.path.join("data_raw", "J359602.csv")
df = pd.read_csv(data_path)

print("Dataset loaded. Shape:", df.shape)

# BUILD VARIABLE MAP

variable_map = {
    1999: {
        "income": "ER16462",
        "age": "ER13010",
        "marital": "ER13021",
        "house_value": "ER13041",
        "debts": "ER15031",
        "employment": "ER33512",
        "education": "ER16516",
        "race": "ER15928",
        "interview_id": "ER13002",
    },
    2001: {
        "income": "ER20456",
        "age": "ER17013",
        "marital": "ER17024",
        "house_value": "ER17044",
        "debts": "ER19227",
        "employment": "ER33612",
        "education": "ER20457",
        "race": "ER19989",
        "interview_id": "ER17002",
    },
    2003: {
        "income": "ER24099",
        "age": "ER21017",
        "marital": "ER21023",
        "house_value": "ER21043",
        "debts": "ER22622",
        "employment": "ER33712",
        "education": "ER24148",
        "race": "ER23426",
        "interview_id": "ER21002",
    },
    2005: {
        "income": "ER28037",
        "age": "ER25017",
        "marital": "ER25023",
        "house_value": "ER25029",
        "debts": "ER26603",
        "employment": "ER33813",
        "education": "ER28047",
        "race": "ER23334",
        "interview_id": "ER25002",
    },
    2007: {
        "income": "ER41027",
        "age": "ER36017",
        "marital": "ER36023",
        "house_value": "ER36029",
        "debts": "ER37621",
        "employment": "ER33913",
        "education": "ER41037",
        "race": "ER36037",
        "interview_id": "ER36002",
    },
    2009: {
        "income": "ER46935",
        "age": "ER42017",
        "marital": "ER42023",
        "house_value": "ER42030",
        "debts": "ER43612",
        "employment": "ER34016",
        "education": "ER46981",
        "race": "ER42037",
        "interview_id": "ER42002",
    },
    2011: {
        "income": "ER52343",
        "age": "ER47317",
        "marital": "ER47323",
        "house_value": "ER47330",
        "debts": "ER52175",
        "employment": "ER34116",
        "education": "ER52405",
        "race": "ER47337",
        "interview_id": "ER47302",
    },
    2013: {
        "income": "ER58152",
        "age": "ER53017",
        "marital": "ER53023",
        "house_value": "ER53030",
        "debts": "ER57976",
        "employment": "ER34216",
        "education": "ER58223",
        "race": "ER53037",
        "interview_id": "ER53002",
    },
    2015: {
        "income": "ER65349",
        "age": "ER60017",
        "marital": "ER60024",
        "house_value": "ER60031",
        "debts": "ER65156",
        "employment": "ER34317",
        "education": "ER65459",
        "race": "ER64810",
        "interview_id": "ER60002",
    },
    2017: {
        "income": "ER71426",
        "age": "ER66017",
        "marital": "ER66024",
        "house_value": "ER66031",
        "debts": "ER71492",
        "employment": "ER34516",
        "education": "ER66018",
        "race": "ER70882",
        "interview_id": "ER66002",
    },
    2019: {
        "income": "ER77448",
        "age": "ER72017",
        "marital": "ER72024",
        "house_value": "ER72031",
        "debts": "ER77521",
        "employment": "ER34716",
        "education": "ER72018",
        "race": "ER76897",
        "interview_id": "ER72002",
    },
    2021: {
        "income": "ER81775",
        "age": "ER78017",
        "marital": "ER78025",
        "house_value": "ER78032",
        "debts": "ER81848",
        "employment": "ER34916",
        "education": "ER78018",
        "race": "ER81144",
        "interview_id": "ER78002",
    },
    2023: {
        "income": "ER85629",
        "age": "ER82017",
        "marital": "ER82026",
        "house_value": "ER82033",
        "debts": "ER85702",
        "employment": "ER35116",
        "education": "ER82018",
        "race": "ER85121",
        "interview_id": "ER82002",
    }
}

# Save the variable map for later scripts
with open("data_clean/variable_map.json", "w") as f:
    json.dump(variable_map, f, indent=4)

print("Variable map saved to data_clean/variable_map.json")