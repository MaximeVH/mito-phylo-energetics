# Fig 3: Spearman correlations of life-history traits and DEB parameters
#
# Output (never overwritten): figures/Fig3_correlation_heatmaps.{png,pdf}

include(joinpath(@__DIR__, "..", "..", "config.jl"))
using CSV, DataFrames, Statistics, StatsBase, Printf, LaTeXStrings
import CairoMakie as Mke
Mke.activate!(type="png")

const MEASURED = ["am", "Wwi", "Ri", "Wwb", "Li", "ab"]
const ESTIMATED = ["E_G", "E_Hb", "F_m", "T_A", "h_a", "k_J", "kap", "kap_P",
                   "kap_R", "kap_X", "p_Am", "p_M", "p_T", "s_G", "v", "E_Hp"]
const FIG_STEM = joinpath(FIGURE_DIR, "Fig3_correlation_heatmaps")

coll = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
obs = Dict{Tuple{String,String},Float64}()
for r in eachrow(coll)
    (ismissing(r.Species) || ismissing(r.Data) || ismissing(r.Observed)) && continue
    v = r.Observed isa Number ? Float64(r.Observed) : NaN
    isfinite(v) || continue
    key = (String(r.Species), String(r.Data))
    haskey(obs, key) || (obs[key] = v)
end
species = sort(unique(String.(skipmissing(coll.Species))))
complete = [s for s in species if all(haskey(obs, (s, d)) for d in MEASURED)]
meas = DataFrame([Symbol(d) => [obs[(s, d)] for s in complete] for d in MEASURED])
@printf("species with all six measured quantities: %d\n", nrow(meas))

tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
num(x) = (!ismissing(x) && x isa Number) ? Float64(x) : NaN
est = DataFrame([Symbol(c) => num.(tref[!, c]) for c in ESTIMATED])
est = est[.!isnan.(est.E_Hp), :]
est = est[completecases(est), :]
@printf("entries with all sixteen estimated parameters: %d\n", nrow(est))

# Order: as in Tables 1-2 (count order), not ASCII order
const MEAS_ORDER = ["Li", "Ri", "Wwb", "Wwi", "ab", "am"]
const EST_ORDER  = ["E_G", "E_Hb", "E_Hp", "F_m", "T_A", "h_a", "k_J", "kap", "kap_P", "kap_R",
                    "kap_X", "p_Am", "p_M", "p_T", "s_G", "v"]

spearman(df, cols) = corspearman(Matrix(df[:, cols]))

MEAS_S = spearman(meas, MEAS_ORDER); EST_S = spearman(est, EST_ORDER)

# figure
const PRETTY = Dict(
    "am" => L"a_m", "ab" => L"a_b", "Wwi" => L"W_{wi}", "Wwb" => L"W_{wb}",
    "Ri" => L"R_i", "Li" => L"L_i",
    "E_G" => L"[E_G]", "E_Hb" => L"E_H^b", "E_Hp" => L"E_H^p",
    "F_m" => L"\{F_m\}", "T_A" => L"T_A", "h_a" => L"\ddot{h}_a", "k_J" => L"\dot{k}_J",
    "kap" => L"\kappa", "kap_P" => L"\kappa_P", "kap_R" => L"\kappa_R",
    "kap_X" => L"\kappa_X", "p_Am" => L"\{\dot{p}_{Am}\}", "p_M" => L"[\dot{p}_M]",
    "p_T" => L"\{\dot{p}_T\}", "s_G" => L"s_G", "v" => L"\dot{v}")
label(c) = get(PRETTY, c, c)

function panel!(fig, col, M, cols, title; annotate)
    n = length(cols)
    ax = Mke.Axis(fig[1, col], title=title, aspect=Mke.DataAspect(), titlesize=20,
                  xticks=(1:n, [label(c) for c in cols]), yticks=(1:n, [label(c) for c in cols]),
                  xticklabelrotation=π/4, xticklabelsize=n > 8 ? 19 : 23,
                  yticklabelsize=n > 8 ? 19 : 23, yreversed=false)
    hm = Mke.heatmap!(ax, 1:n, 1:n, permutedims(M), colormap=Mke.Reverse(:RdBu), colorrange=(-1.0, 1.0))
    if annotate
        for i in 1:n, j in 1:n
            Mke.text!(ax, j, i; text=@sprintf("%.2f", M[i, j]), align=(:center, :center),
                      fontsize=15, color=abs(M[i, j]) > 0.6 ? :white : :black)
        end
    end
    hm
end

if isfile(FIG_STEM * ".png") || isfile(FIG_STEM * ".pdf")
    println("figure exists, kept: ", FIG_STEM)
else
    fig = Mke.Figure(size=(1560, 740), fontsize=17)
    panel!(fig, 1, MEAS_S, MEAS_ORDER, "Life history data"; annotate=true)
    hm = panel!(fig, 2, EST_S, EST_ORDER,
                "DEB parameters at 20$(Char(0x00B0))C"; annotate=false)
    Mke.Colorbar(fig[1, 3], hm, width=16, labelsize=18, ticklabelsize=15, label="Spearman correlation")
    Mke.save(FIG_STEM * ".png", fig, px_per_unit=3); Mke.save(FIG_STEM * ".pdf", fig)
    println("written: ", FIG_STEM, ".{png,pdf}")
end
