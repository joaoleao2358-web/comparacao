import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


df = pd.read_csv("MBA.csv")

print(df.head())

df = df.dropna(subset=["admission"])

X = df.drop(columns=["admission", "application_id"])
y = df["admission"]

cat_cols = X.select_dtypes(include=["object", "bool"]).columns
num_cols = X.select_dtypes(exclude=["object", "bool"]).columns


preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        num_cols
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        cat_cols
    )
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


modelos = {
    "Regressão Logística":
        LogisticRegression(max_iter=1000),

    "KNN":
        KNeighborsClassifier(n_neighbors=7),

    "Árvore de Decisão":
        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )
}

resultados = []


for nome, modelo in modelos.items():

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("modelo", modelo)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    rec = recall_score(
        y_test,
        y_pred,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    resultados.append([nome, acc, prec, rec, f1])

    print("\n", "="*50)
    print(nome)
    print(classification_report(y_test, y_pred))


resultado_df = pd.DataFrame(
    resultados,
    columns=[
        "Modelo",
        "Acurácia",
        "Precisão",
        "Recall",
        "F1-Score"
    ]
)

print("\nResultados:")
print(resultado_df)


resultado_df.plot(
    x="Modelo",
    y=["Acurácia", "Precisão", "Recall", "F1-Score"],
    kind="bar"
)

plt.title("Comparação dos Modelos")
plt.ylabel("Valor")
plt.tight_layout()
plt.show()