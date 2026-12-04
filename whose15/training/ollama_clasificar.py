# Clasifica con un LLM local (Ollama) los lugares etiquetados a mano y mide el acierto.
# Uso: instalar Ollama, ejecutar "ollama pull llama3.1:8b" y después "python ollama_clasificar.py"
import csv, json, urllib.request

MODELO = "llama3.1:8b"
CATS = ["Supermercado", "Médico de cabecera", "Pediatra", "Otro médico o salud", "Farmacia",
        "Guardería o colegio", "Parque o zona de juegos", "Deporte", "Cultura y ocio",
        "Universidad", "No sirve"]

PROMPT = """Eres un asistente que clasifica lugares de Aachen (Alemania) para un mapa de la ciudad de 15 minutos.
Lugar: "{name}". Etiqueta de OpenStreetMap: {tag}. Especialidad: {spec}.
Elige UNA categoría de esta lista y responde solo con JSON {{"categoria": "..."}}:
{cats}
"No sirve" = cualquier lugar que no cubre una necesidad diaria de la lista (bares, tiendas de ropa, peluquerías, oficinas...).
"Médico de cabecera" = Hausarzt / Allgemeinmedizin / médico general."""

def preguntar(r):
    body = json.dumps({"model": MODELO, "format": "json", "stream": False,
                       "prompt": PROMPT.format(name=r["name"], tag=r["tag"], spec=r["spec"] or "ninguna",
                                               cats=", ".join(CATS))}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req).read())["response"]
    try:
        return json.loads(out).get("categoria", "?")
    except Exception:
        return "?"

rows = [r for r in csv.DictReader(open("dataset.csv", encoding="utf-8")) if r["source"] == "manual"]
aciertos = 0
with open("resultados_llm.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Nombre", "Etiqueta correcta", "Respuesta del LLM", "Acierta"])
    for r in rows:
        p = preguntar(r)
        ok = p == r["label"]
        aciertos += ok
        w.writerow([r["name"], r["label"], p, "sí" if ok else "no"])
        print(("OK " if ok else "-- ") + r["name"], "->", p)
print(f"\nAcierto del LLM: {aciertos}/{len(rows)} = {aciertos/len(rows):.0%}")
