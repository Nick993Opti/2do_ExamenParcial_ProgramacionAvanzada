###############################
# plantvillage_seccion3.jl
# Pipeline completo en un solo archivo
# - Utilidades (listar, cargar, gris, binarizar)
# - SECCIÓN 3: características y CSV
###############################

import Pkg
Pkg.activate(@__DIR__)   # activamos el proyecto donde está este archivo

using FileIO
using ImageIO
using Images
using Statistics
using StatsBase       # para quantile
using DataFrames
using CSV

# ==== RUTA BASE DE LOS DATOS ====
const ROOT_DIR = joinpath(@__DIR__, "data", "PlantVillage")

# ======================================================
# 1. UTILIDADES GENERALES (previas a sección 3)
# ======================================================

# 1.1 Listar imágenes y clases
"""
    list_images(root_dir::AbstractString) -> Vector{NamedTuple}

Recorre las subcarpetas de `root_dir` y devuelve un vector de
(named tuples) con:
    (filename = ruta_completa, class = nombre_de_la_carpeta)
"""
function list_images(root_dir::AbstractString)
    classes = filter(entry -> isdir(joinpath(root_dir, entry)), readdir(root_dir))

    image_list = NamedTuple[]
    valid_exts = [".png", ".jpg", ".jpeg"]

    for cls in classes
        folder = joinpath(root_dir, cls)
        for fname in readdir(folder)
            f_lower = lowercase(fname)
            if any(ext -> endswith(f_lower, ext), valid_exts)
                fullpath = joinpath(folder, fname)
                push!(image_list, (filename = fullpath, class = cls))
            end
        end
    end

    return image_list
end

# 1.2 Cargar imagen RGB
"""
    load_rgb_image(path::AbstractString)

Carga una imagen desde `path` y la devuelve en formato RGB.
"""
function load_rgb_image(path::AbstractString)
    img = load(path)
    rgb_img = colorview(RGB, img)   # asegurar RGB
    return rgb_img
end

# 1.3 Convertir a escala de grises
"""
    rgb_to_gray_array(rgb_img) -> Array{Float64,2}

Convierte una imagen RGB a escala de grises y devuelve
una matriz 2D de Float64 en [0, 1].
"""
function rgb_to_gray_array(rgb_img)
    gray_img = Gray.(rgb_img)
    gray_array = Float64.(gray_img)
    return gray_array
end

# 1.4 Binarización por umbral (media de intensidades)
"""
    binarize_gray(gray_array; method=:mean, thresh=nothing)
        -> (binary_img::BitMatrix, threshold::Float64)

Binariza la imagen en gris usando el método especificado.
  - :mean   -> usa la media de intensidades como umbral
  - :fixed  -> usa un umbral fijo (thresh), por defecto 0.5
"""
function binarize_gray(gray_array; method=:mean, thresh=nothing)
    if method == :mean
        t = mean(gray_array)
    elseif method == :fixed
        t = isnothing(thresh) ? 0.5 : thresh
    else
        error("Método de binarización no soportado: $method")
    end

    binary_img = gray_array .>= t   # BitMatrix

    return binary_img, t
end

# ======================================================
# SECCIÓN 3 — EXTRACCIÓN DE CARACTERÍSTICAS
# (dividida en 3.1, 3.2, 3.3, 3.4)
# ======================================================

# ------------------------------------------------------
# 3.1 Contraste local
# ------------------------------------------------------
"""
    compute_local_contrast(gray_array) -> Float64

Calcula una medida de contraste local como el promedio
de diferencias absolutas entre vecinos verticales y horizontales.
"""
function compute_local_contrast(gray_array)
    H, W = size(gray_array)
    diffs = Float64[]
    sizehint!(diffs, 2 * (H - 1) * (W - 1))

    for i in 1:H-1, j in 1:W-1
        # vecino vertical
        push!(diffs, abs(gray_array[i, j] - gray_array[i+1, j]))
        # vecino horizontal
        push!(diffs, abs(gray_array[i, j] - gray_array[i, j+1]))
    end

    return mean(diffs)
end

# ------------------------------------------------------
# 3.2 Extracción de características por imagen
# ------------------------------------------------------
"""
    extract_features(gray_array, binary_img, threshold)

Devuelve un NamedTuple con todas las características:
- mean_gray, std_gray, min_gray, max_gray
- median_gray, p25_gray, p75_gray
- white_ratio, black_ratio
- energy_gray, local_contrast
- threshold
"""
function extract_features(gray_array, binary_img, threshold)
    H, W = size(gray_array)
    N = length(gray_array)  # no se usa directamente, pero deja claro tamaño

    # Aplanamos para algunas operaciones estadísticas
    g_vec = vec(gray_array)

    # 3.2.1 Momentos básicos
    mean_gray = mean(g_vec)
    std_gray  = std(g_vec)
    min_gray  = minimum(g_vec)
    max_gray  = maximum(g_vec)

    # 3.2.2 Estadísticos de orden
    median_gray = median(g_vec)
    p25_gray    = quantile(g_vec, 0.25)
    p75_gray    = quantile(g_vec, 0.75)

    # 3.2.3 Proporciones de píxeles blancos/negros (imagen binaria)
    Nbin        = length(binary_img)
    white_ratio = count(x -> x, binary_img) / Nbin
    black_ratio = 1.0 - white_ratio

    # 3.2.4 Energía de la imagen en gris
    energy_gray = mean(g_vec .^ 2)

    # 3.2.5 Contraste local
    local_contrast = compute_local_contrast(gray_array)

    return (
        mean_gray      = mean_gray,
        std_gray       = std_gray,
        min_gray       = min_gray,
        max_gray       = max_gray,
        median_gray    = median_gray,
        p25_gray       = p25_gray,
        p75_gray       = p75_gray,
        white_ratio    = white_ratio,
        black_ratio    = black_ratio,
        energy_gray    = energy_gray,
        local_contrast = local_contrast,
        threshold      = threshold,
    )
end

# ------------------------------------------------------
# 3.3 Pipeline de procesamiento por imagen y dataset
# ------------------------------------------------------
"""
    process_single_image(info::NamedTuple)

`info` debe tener campos:
    - filename
    - class

Pasos:
   - carga RGB
   - conversión a gris
   - binarización
   - extracción de características

Devuelve un NamedTuple con:
    filename, class, mean_gray, ..., local_contrast, threshold
"""
function process_single_image(info)
    println("Procesando: ", info.filename, "  (clase = ", info.class, ")")

    # Cargar RGB
    rgb_img = load_rgb_image(info.filename)

    # Gris
    gray_array = rgb_to_gray_array(rgb_img)

    # Binaria (umbral = media)
    binary_img, t = binarize_gray(gray_array; method = :mean)

    # Características
    feats = extract_features(gray_array, binary_img, t)

    # Mezclamos info de archivo/clase + características
    return merge( (filename = info.filename, class = info.class), feats )
end

"""
    build_features_dataset(image_infos) -> DataFrame

Procesa todas las imágenes listadas y regresa un DataFrame
con una fila por imagen y las columnas especificadas.
"""
function build_features_dataset(image_infos)
    rows = NamedTuple[]
    total = length(image_infos)
    println("Número total de imágenes a procesar: $total")

    for (k, info) in enumerate(image_infos)
        row = process_single_image(info)
        push!(rows, row)

        # Mensaje de progreso cada 50 imágenes
        if k % 50 == 0
            println("  -> Procesadas $k / $total imágenes...")
        end
    end

    return DataFrame(rows)
end

# ------------------------------------------------------
# 3.4 MAIN — Generar el CSV con todas las características
# ------------------------------------------------------
function main()
    println("Directorio raíz de datos: $ROOT_DIR")

    imgs = list_images(ROOT_DIR)
    println("Número total de imágenes encontradas: ", length(imgs))

    if isempty(imgs)
        println("No se encontraron imágenes. Verifica la ruta y las subcarpetas.")
        return
    end

    df = build_features_dataset(imgs)

    # Mostrar un resumen rápido
    println("\nPrimeras filas del DataFrame:")
    show(first(df, 5), allcols = true, allrows = true)
    println("\n\nTotal de filas en el DataFrame: ", nrow(df))
    println("Total de columnas en el DataFrame: ", ncol(df))

    # Guardar CSV en la carpeta del proyecto
    out_path = joinpath(@__DIR__, "features_plantvillage.csv")
    CSV.write(out_path, df)
    println("\nCSV guardado en: $out_path")
end

# Ejecutar main si se corre este archivo directamente
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
