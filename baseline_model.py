import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, classification_report, confusion_matrix, auc, roc_curve, roc_auc_score


data_dir = Path('/Users/Sebastian_Keller_Rolsted/ML_projekts/vertebral_column/data')
features = ['pelvic_tilt', 'lumbar_lordosis_angle', 'sacral_slope', 'pelvic_radius', 'degree_spondylolisthesis']
outcome = 'class'

#load data
data = pd.read_csv(data_dir/'train_data.csv')

x = data[features]
y = data[outcome]

dummy_clf = DummyClassifier(strategy='most_frequent').fit(x,y)



def evaluation(x, y, model, verbose):
    y_pred = cross_val_predict(model, x, y, cv=5)
    y_pred_proba = cross_val_predict(model, x, y, cv=5, method='predict_proba')
    labels = sorted(['SL', 'DH', 'NO'])
    cm = confusion_matrix(y, y_pred, labels=labels)
    auc = roc_auc_score(y_true=y, y_score = y_pred_proba, multi_class='ovr', average=None, labels=labels)
    class_report = classification_report(y,y_pred, output_dict=True)
    acc = class_report.pop('accuracy')
    eval_df = pd.DataFrame(class_report).T
    eval_df['accuracy'] = acc
    eval_df['auc'] = pd.Series(auc, labels)
    
    print(eval_df)

if __name__ == "__main__":
    evaluation(x, y, dummy_clf, verbose=False)