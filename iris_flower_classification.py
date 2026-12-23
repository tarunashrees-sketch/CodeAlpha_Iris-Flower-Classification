import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data():
    iris = load_iris()

    # Create a DataFrame for the features
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

    # Add the target (species numbers) and target names (actual species text)
    df["target"] = iris.target
    df["species"] = df["target"].map({i: name for i, name in enumerate(iris.target_names)})

    print(f"Dataset loaded successfully with shape: {df.shape}")
    return df, iris.target_names

def evaluate_model(model,X_train, X_test,y_train, y_test, target_names):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{model.__class__.__name__}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    return y_pred

def plot_feature_importance(model,X):
    imp=model.feature_importances_
    indices = np.argsort(imp)[::-1]
    plt.figure(figsize=(10, 6))
    plt.bar(range(X.shape[1]), imp[indices], align="center")
    plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45)
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Feature Importance - Random Forest") 
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
    plt.show()

def train_pipeline(df, target_names):
    X = df.drop(columns=["target", "species"])
    y = df["target"]

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=20, stratify=y)

    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200,random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100,random_state=42)
    }
    result=[]
    confusion_matrices = {}

    for name,model in models.items():
        y_pred=evaluate_model(model,X_train_scaled, X_test_scaled,y_train, y_test, target_names)
        cm=confusion_matrix(y_test, y_pred)
        confusion_matrices[name] = cm
        print("-" * 50)
        accuracy=accuracy_score(y_test, y_pred)
        result.append({"Model:": name,"Accuracy:": accuracy})
        if name=="Random Forest":
            plot_feature_importance(model,X)

    plot_all_confusion_matrices(confusion_matrices,target_names)
    result_df=pd.DataFrame(result)
    print(result_df.sort_values(by="Accuracy:", ascending=False))

def plot_all_confusion_matrices(confusion_matrices, target_names):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    df, target_names = load_and_prepare_data()
    train_pipeline(df, target_names)
