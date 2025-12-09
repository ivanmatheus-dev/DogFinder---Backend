import torch
from sentence_transformers import SentenceTransformer, util
from PIL import Image
import time
from deep_translator import GoogleTranslator

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"CUDA disponível? {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Nome da Placa: {torch.cuda.get_device_name(0)}")

def mostrar_uso_vram():
    if torch.cuda.is_available():
        alocado = torch.cuda.memory_allocated(0) / 1024 ** 3
        reservado = torch.cuda.memory_reserved(0) / 1024 ** 3

        print(f" VRAM Alocada (Modelos/Tensores): {alocado:.2f} GB")
        print(f" VRAM Reservada (Cache PyTorch):   {reservado:.2f} GB")
    else:
        print("CUDA não disponível.")


print("--- Antes de carregar ---")
mostrar_uso_vram()

print("Carregando modelo VISUAL...")
model = SentenceTransformer('clip-ViT-B-32', device=device)

print("\n--- Depois de carregar o modelo ---")
mostrar_uso_vram()

def calcular_match(texto_pt, caminho_imagem):
    texto_en = GoogleTranslator(source='pt', target='en').translate(texto_pt)
    print(f"Traduzido: '{texto_pt}' -> '{texto_en}'")

    vetor_texto = model.encode(texto_en)
    vetor_imagem = model.encode(Image.open(caminho_imagem))

    # 3. Comparar
    score = util.cos_sim(vetor_texto, vetor_imagem)
    return score.item() * 100

def comparar_imagens(caminho_img1, caminho_img2):
    try:
        img1 = Image.open(caminho_img1)
        img2 = Image.open(caminho_img2)

        print("Gerando vetores das imagens...")
        start_time = time.time()

        # USA O MODELO VISUAL PARA IMAGENS
        img1_embedding = model.encode(img1)
        img2_embedding = model.encode(img2)

        end_time = time.time()
        print(f"Vetores gerados em {end_time - start_time:.4f} segundos.")

        score = util.cos_sim(img1_embedding, img2_embedding)
        return score.item() * 100

    except Exception as e:
        print(f"Erro ao processar imagens: {e}")
        return 0.0

# --- Teste de Imagem x Imagem ---
foto_perdido = "dalmata2.jpg"
foto_encontrado = "damalta1.jpg"

similarity = comparar_imagens(foto_perdido, foto_encontrado)

print(f"\n--- Resultado Visual ---")
print(f"Similaridade entre as fotos: {similarity:.2f}%")


descricao = "Cachorro branco com manchas pretas estilo dálmata em um campo com grama"
resultado = calcular_match(descricao, foto_perdido)

vector_texto = model.encode(descricao)

img_ref = Image.open(foto_perdido)
vector_imagem = model.encode(img_ref)

score_txt_img = util.cos_sim(vector_texto, vector_imagem)
print(f"\n--- Resultado Texto x Imagem ---")
print(f"A descrição bate com a foto em: {score_txt_img.item() * 100:.2f}%")

print(f"\n--- Resultado Otimizado ---")
print(f"Score de Similaridade: {resultado:.2f}%")

# Interpretação para seu App
if resultado > 23: # Ajuste o threshold para a realidade do CLIP
    print(" ALERTA: O sistema detectou que é o cachorro procurado!")
else:
    print(" O sistema acha que não é o mesmo cachorro.")