from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import decode_predictions, preprocess_input
from io import BytesIO
import os
import base64


def predict(request):
  if request.method == 'GET':
    form = ImageUploadForm()
    return render(request, 'home.html', {'form': form})
  if request.method == 'POST':
    form = ImageUploadForm(request.POST, request.FILES)
    if form.is_valid():
      uploaded_file = form.cleaned_data['image']
      #img_file = BytesIO(img_file.read())

      #画像をBase64に変換してテンプレートへ渡す
      uploaded_file.seek(0)
      encoded_img = base64.b64encode(uploaded_file.read()).decode('utf-8')
      img_data = f"data:{uploaded_file.content_type};base64,{encoded_img}"

      #画像読み込み
      uploaded_file.seek(0)
      img_for_model = BytesIO(uploaded_file.read())
      img = load_img(img_for_model, target_size=(224, 224))
      img_array = img_to_array(img)
      img_array = img_array.reshape((1, 224, 224, 3))
      img_array = preprocess_input(img_array)

      #モデルロード
      model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16.h5')
      model = load_model(model_path)

      #予測
      preds = model.predict(img_array)
      decoded = decode_predictions(preds, top=5)[0] 

      #ラベル名、確率に変換
      prediction = [(label, prob * 100) for (_, label, prob) in decoded]

      return render(request, 'home.html', {'form': form, 'prediction': prediction, 'img_data': img_data,})
    else:
      form = ImageUploadForm()
      return render(request, 'home.html', {'form': form})
