"""Descarga, verifica y descomprime los datos públicos usados en los experimentos.

Ocupa unos 700 MB comprimidos y varios gigabytes una vez descomprimidos.
"""
import hashlib
import json
import urllib.request
import zipfile

from comun import DATOS

AGENTE = {"User-Agent": "research-client/1.0"}
ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"
ARCHIVOS = [  # carpeta, registro de Zenodo, nombre, suma MD5
    ("bgl", 8196385, "BGL.zip", "4452953c470f2d95fcb32d5f6e733f7a"),
    ("hdfs", 8196385, "HDFS_v1.zip", "76a24b4d9a6164d543fb275f89773260"),
    ("re1ob", 14590730, "RE1-OB.zip", "47cce26ed24140e8974e68f9db2a5e9c"),
    ("re1ss", 14590730, "RE1-SS.zip", "d2b15cbd3bb3cf6ec5f3cc65f7fac225"),
    ("re1tt", 14590730, "RE1-TT.zip", "48a26925ce47fd4bcfbedbae4f31475b"),
]
UCI = ("https://archive.ics.uci.edu/static/public/498/"
       "incident+management+process+enriched+event+log.zip")
NAB = "https://raw.githubusercontent.com/numenta/NAB/master/"


def abrir(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENTE), timeout=120)


def descargar(url, destino, md5=None):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not destino.exists():
        with abrir(url) as r, open(destino, "wb") as f:
            while bloque := r.read(1 << 20):
                f.write(bloque)
    if md5 and hashlib.md5(destino.read_bytes()).hexdigest() != md5:
        raise ValueError(f"Suma MD5 incorrecta: {destino.name}")
    print("ok", destino.name)


def descomprimir(archivo):
    destino = (archivo.parent / "x").resolve()
    with zipfile.ZipFile(archivo) as z:
        for miembro in z.namelist():
            ruta = (destino / miembro).resolve()
            if destino not in ruta.parents and ruta != destino:
                raise ValueError(f"Ruta no permitida en el archivo: {miembro}")
        z.extractall(destino)


def main():
    for carpeta, registro, nombre, md5 in ARCHIVOS:
        descargar(ZENODO.format(registro, nombre), DATOS / carpeta / nombre, md5)
        descomprimir(DATOS / carpeta / nombre)
    descargar(UCI, DATOS / "uci" / "incident.zip")
    descomprimir(DATOS / "uci" / "incident.zip")
    for carpeta in ("realKnownCause", "realAWSCloudwatch"):
        url = f"https://api.github.com/repos/numenta/NAB/contents/data/{carpeta}"
        with abrir(url) as r:
            for elemento in json.load(r):
                if elemento["name"].endswith(".csv"):
                    nombre = elemento["name"].replace("/", "_").replace("\\", "_")
                    descargar(f"{NAB}data/{carpeta}/{nombre}", DATOS / "nab" / carpeta / nombre)
    descargar(NAB + "labels/combined_windows.json", DATOS / "nab" / "combined_windows.json")


if __name__ == "__main__":
    main()
