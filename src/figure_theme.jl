# Shared Makie theme for the figures
#
# Call paper_theme!(), build with figure(width=:double, height_cm=...), and
# write with save_figure. Arms are told apart by colour and marker shape.

import CairoMakie as Mke

const CM = 72 / 2.54                       # points per centimetre
const WIDTH = (single = 8.5CM, double = 17.5CM)

const INK       = Mke.RGBf(0.043, 0.043, 0.043)   # #0b0b0b  primary text
const INK_2     = Mke.colorant"#52514e"           # secondary text
const MUTED     = Mke.colorant"#898781"           # axes, neutral marks
const GRID      = Mke.colorant"#e1e0d9"           # hairline grid
const SURFACE   = Mke.colorant"#ffffff"

const BLUE   = Mke.colorant"#2a78d6"
const ORANGE = Mke.colorant"#eb6834"
const AQUA   = Mke.colorant"#1baf7a"

"""Colour and marker per arm. The phylogenetic baseline takes slot 1 because
it is the reference every other arm is compared against. Other phylogenetic
arms share its hue as hollow markers (`fill = SURFACE`), so hue marks the data
type and fill the method, without spending a further categorical slot."""
const ARM_STYLE = Dict(
    "PGLS-lambda"   => (color=BLUE,   marker=:circle,   label="PGLS-λ"),
    # Filled, in a darker blue than PGLS-lambda: same (phylogenetic) family, but
    # distinguishable from the filled circle where the two overlap.
    "PhyloNN1"      => (color=Mke.colorant"#173f7a", marker=:hexagon, label="PhyloNN1"),
    "Mit k-mer GBM" => (color=ORANGE, marker=:diamond,  label="Mitogenome k-mer GBM"),
    "Mit Evo2 GBM"  => (color=AQUA,   marker=:utriangle, label="Mitogenome Evo2 GBM"),
    "COI k-mer GBM" => (color=MUTED,  marker=:rect,     label="COI k-mer GBM"),
    "TaxonMean"     => (color=INK_2,  marker=:xcross,   label="TaxonMean"),
)

using LaTeXStrings

"""Target symbols as LaTeX, in the notation of the correlation-heatmap figure
(correlation_heatmaps_figure.jl), so every figure labels a quantity the same
way. Rendered by Makie's MathTeXEngine; no LaTeX installation is needed."""
const TARGET_LATEX = Dict(
    "ab" => L"a_b", "am" => L"a_m", "Lb" => L"L_b", "Li" => L"L_i", "Lim" => L"L_{im}",
    "Lp" => L"L_p", "Ri" => L"R_i", "tg" => L"t_g", "tp" => L"t_p", "tx" => L"t_x",
    "Wwb" => L"W_{wb}", "Wwi" => L"W_{wi}", "Wwim" => L"W_{wim}", "Wwp" => L"W_{wp}",
    "E_G" => L"[E_G]", "E_Hb" => L"E_H^b", "E_Hj" => L"E_H^j", "E_Hp" => L"E_H^p",
    "E_Hx" => L"E_H^x", "h_a" => L"h_a", "p_Am" => L"p_{Am}", "p_M" => L"p_M",
    "kap" => L"\kappa", "v" => L"v", "k_J" => L"k_J")

target_label(t) = TARGET_LATEX[t]

function paper_theme!(; fontsize=8)
    Mke.set_theme!(Mke.Theme(
        fontsize = fontsize,
        fonts = (regular = "TeX Gyre Heros Makie", bold = "TeX Gyre Heros Makie Bold"),
        textcolor = INK,
        backgroundcolor = SURFACE,
        figure_padding = (4, 8, 4, 4),
        Axis = (
            backgroundcolor = SURFACE,
            xgridcolor = GRID, ygridcolor = GRID, xgridwidth = 0.5, ygridwidth = 0.5,
            ygridvisible = false,
            spinewidth = 0.6, bottomspinecolor = MUTED, leftspinecolor = MUTED,
            topspinevisible = false, rightspinevisible = false,
            xtickcolor = MUTED, ytickcolor = MUTED, xticksize = 3, yticksize = 3,
            xtickwidth = 0.6, ytickwidth = 0.6,
            xticklabelcolor = INK_2, yticklabelcolor = INK,
            xlabelsize = fontsize, ylabelsize = fontsize,
            titlesize = fontsize, titlefont = :bold, titlealign = :left,
            xlabelpadding = 2, ylabelpadding = 2,
        ),
        Legend = (framevisible = false, labelsize = fontsize, padding = (0, 0, 0, 0),
                  patchsize = (8, 8), rowgap = 0, colgap = 10),
        Lines = (linewidth = 1.0,),
        Scatter = (markersize = 6, strokewidth = 0.6, strokecolor = SURFACE),
    ))
end

"""Scatter keyword arguments for an arm: filled markers carry a surface ring,
hollow ones are drawn as a ring in the arm's colour."""
marker_kw(st) = haskey(st, :fill) ?
    (color=st.fill, strokecolor=st.color, strokewidth=1.0, marker=st.marker) :
    (color=st.color, strokecolor=SURFACE, strokewidth=0.6, marker=st.marker)

figure(; width=:double, height_cm) =
    Mke.Figure(size=(getproperty(WIDTH, width), height_cm * CM))

"""Write PDF (vector, for the manuscript) and PNG (for previews) side by side."""
function save_figure(fig, stem; dir=FIGURE_DIR)
    mkpath(dir)
    Mke.save(joinpath(dir, stem * ".pdf"), fig; pt_per_unit=1)
    Mke.save(joinpath(dir, stem * ".png"), fig; px_per_unit=300 / 72)
    println("wrote ", joinpath(dir, stem), ".{pdf,png}")
end
