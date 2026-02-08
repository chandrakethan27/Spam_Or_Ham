from lime.lime_text import LimeTextExplainer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

def explain_prediction(model, text_instance, class_names=['Ham', 'Spam']):
    """
    Explains the prediction of a single text instance using LIME.
    """
    explainer = LimeTextExplainer(class_names=class_names)
    
    # Create a prediction function that relies on the pipeline
    # LIME expects a function that takes a list of strings and returns probabilities
    predict_fn = lambda x: model.predict_proba(x)
    
    exp = explainer.explain_instance(text_instance, predict_fn, num_features=10)
    
    print("Prediction explanation:")
    # exp.show_in_notebook(text=True) # For notebook
    fig = exp.as_pyplot_figure()
    plt.show() # Display plot
    
    # Also print list
    print(exp.as_list())
    return exp
