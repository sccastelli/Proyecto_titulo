import os
import pandas as pd

EXCEL = os.path.expanduser(
    "~/memoria_tdt/preparacion/Dataset_biopsias.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/data_dictionary.xlsx"
)

xls = pd.ExcelFile(EXCEL)

print("Hojas disponibles:")
print(xls.sheet_names)

# Leer la hoja del diccionario
dic = pd.read_excel(EXCEL, sheet_name="Diccionario")

print("\nShape diccionario:", dic.shape)

print("\nColumnas:")
for c in dic.columns:
    print("-", c)

print("\nPrimeras 20 filas:")
print(dic.head(20).to_string(index=False))

dic.to_excel(SALIDA, index=False)

print("\nGuardado en:")
print(SALIDA)
