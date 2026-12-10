# Fig 4: phylogenetic and mitogenomic prediction on AmP
#
# Prints the Delta R^2 summary for the caption. Refuses to overwrite.
# Output: figures/Fig4_regression_sequence_vs_phylogeny.{pdf,png}

include(joinpath(@__DIR__, "..", "..", "config.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "figure_theme.jl"))
using CSV, DataFrames, Statistics, Printf

const IN   = joinpath(RESULTS_DIR, "regression_phylogenetic.csv")
const STEM = "Fig4_regression_sequence_vs_phylogeny"
const IN_TUNED = joinpath(RESULTS_DIR, "regression_tuned_gbms.csv")
isfile(joinpath(FIGURE_DIR, STEM * ".pdf")) && (println("exists, kept: ", STEM); exit())

const LHI = ["ab", "am", "Lb", "Li", "Lim", "Lp", "Ri", "tg", "tp", "tx",
             "Wwb", "Wwi", "Wwim", "Wwp"]
# [E_G] is left out: AmP sets it from the taxonomy-assigned specific density d_V
# rather than estimating it, so its R^2 measures recovery of taxonomic class.
const PAR = ["E_Hb", "E_Hj", "E_Hp", "E_Hx", "h_a", "p_Am", "p_M"]
const SEQ_ARMS = ["COI k-mer GBM", "Mit k-mer GBM", "Mit Evo2 GBM"]
# PhyloNN1 (copy the nearest relative) mirrors the usual AmP practice of starting
# from a related species; it is drawn but not used in the Delta R^2 panels.
const SHOWN    = vcat(SEQ_ARMS, "PhyloNN1", "PGLS-lambda")   # drawing order: PGLS on top
const SCHEMES  = ["RandomCV" => "Random cross-validation",
                  "FamilyCV" => "Family-blocked cross-validation"]

"""Exact two-sided Wilcoxon signed-rank p, as in phylogenetic_cv.jl."""
function signed_rank(d)
    d = filter(!iszero, filter(isfinite, d)); n = length(d)
    n < 3 && return NaN
    a = abs.(d); ord = sortperm(a); ranks = zeros(n); i = 1
    while i <= n
        j = i
        while j < n && a[ord[j+1]] == a[ord[i]]; j += 1; end
        ranks[ord[i:j]] .= (i + j) / 2; i = j + 1
    end
    W = sum(ranks[d .> 0]); tot = n * (n + 1) ÷ 2
    c = zeros(Float64, tot + 1); c[1] = 1.0
    for r in 1:n, s in tot:-1:r; c[s+1] += c[s-r+1]; end
    wi = round(Int, W)
    return min(1.0, 2 * min(sum(c[1:wi+1]), sum(c[wi+1:end])) / 2.0^n)
end

# Delta R^2 axis limits of the published figure, fixed so the panels keep the
# manuscript's scale. The plotted differences lie within them (checked below).
const DLIMITS = Dict("RandomCV" => (-0.05, 0.21633521021811347),
                     "FamilyCV" => (-0.058184827139582077, 0.3243208576068038))
df = let d0 = CSV.read(IN, DataFrame), gl = CSV.read(IN_TUNED, DataFrame)
    gl = select(gl, names(d0))
    gl = gl[in.(gl.arm, Ref(SEQ_ARMS)), :]
    d = vcat(d0, gl)
    d[.!((d.scheme .== "FamilyCV") .& (d.seed .== 301)), :]
end
summ = combine(groupby(df, [:target, :arm, :scheme]),
               :r2 => mean => :m, :r2 => (x -> length(x) > 1 ? std(x) : 0.0) => :s,
               nrow => :k)
cell(t, a, s) = (r = summ[(summ.target .== t) .& (summ.arm .== a) .& (summ.scheme .== s), :];
                 nrow(r) == 0 ? (NaN, NaN) : (r.m[1], r.s[1]))

# Every target needs every shown arm under both schemes.
complete(t) = all(isfinite(cell(t, a, s)[1]) for a in SHOWN, (s, _) in SCHEMES)
all(complete, vcat(PAR, LHI)) || error("results incomplete: ", filter(!complete, vcat(PAR, LHI)))
# Rows are placed bottom-up, so table order is reversed to read top-down.
rows_par = reverse(PAR); rows_lhi = reverse(LHI)

# y positions: DEB parameters at the bottom, a gap, then life-history traits.
GAP = 1.2
ypos = Dict{String,Float64}()
for (i, t) in enumerate(rows_par); ypos[t] = i; end
off = length(rows_par) + (isempty(rows_par) ? 0 : GAP)
for (i, t) in enumerate(rows_lhi); ypos[t] = off + i; end
targets = vcat(rows_par, rows_lhi)
ymax = maximum(values(ypos)) + 1.4          # headroom for the group label

paper_theme!()
fig = figure(width=:double, height_cm=2.6 + 0.42 * length(targets))

yt = ([ypos[t] for t in targets], [target_label(t) for t in targets])
xmin = floor(minimum(min(cell(t, a, s)[1] - cell(t, a, s)[2], 0.0)
                     for t in targets, a in SHOWN, (s, _) in SCHEMES) * 10) / 10

for (col, (scheme, title)) in enumerate(SCHEMES)
    ax = Mke.Axis(fig[1, 2col-1], title=title, xlabel="R²", yticks=yt,
                  limits=((xmin, 1.0), (0.3, ymax)))
    col > 1 && Mke.hideydecorations!(ax, ticks=false)
    Mke.vlines!(ax, [0.0], color=MUTED, linewidth=0.6)
    for a in SHOWN
        st = ARM_STYLE[a]
        m = [cell(t, a, scheme)[1] for t in targets]
        s = [cell(t, a, scheme)[2] for t in targets]
        y = [ypos[t] for t in targets]
        Mke.rangebars!(ax, y, m .- s, m .+ s; direction=:x, color=st.color, linewidth=0.8)
        Mke.scatter!(ax, m, y; marker_kw(st)..., label=st.label)
    end
    # group labels in the left margin of the first panel only
    if col == 1
        isempty(rows_lhi) || Mke.text!(ax, xmin + 0.01, off + length(rows_lhi) + 0.55;
            text="Life-history traits", align=(:left, :bottom), color=INK_2, fontsize=7)
        isempty(rows_par) || Mke.text!(ax, xmin + 0.01, length(rows_par) + 0.45;
            text="DEB parameters", align=(:left, :bottom), color=INK_2, fontsize=7)
    end

    # paired difference: PGLS-lambda minus the best sequence arm per target
    d = [cell(t, "PGLS-lambda", scheme)[1] -
         maximum(cell(t, a, scheme)[1] for a in SEQ_ARMS) for t in targets]
    p = signed_rank(d)
    lab = @sprintf("%d/%d ahead, median %+.2f, p = %s", count(>(0), d), length(d),
                   median(d), p < 1e-3 ? @sprintf("%.1e", p) : @sprintf("%.3f", p))
    println(title, ": ", lab)   # for the caption; not drawn
    lo, hi = DLIMITS[scheme]
    (lo <= minimum(d) && maximum(d) <= hi) || error("Delta R^2 outside the fixed axis limits")
    axd = Mke.Axis(fig[1, 2col], xlabel="ΔR²", yticks=yt, title=" ",
                   xticks=Mke.WilkinsonTicks(3, k_min=2, k_max=3),
                   limits=((lo, hi), (0.3, ymax)))
    Mke.hideydecorations!(axd, ticks=false)
    Mke.vlines!(axd, [0.0], color=MUTED, linewidth=0.6)
    Mke.scatter!(axd, d, [ypos[t] for t in targets]; color=INK, marker=:circle,
                 markersize=5)
end
Mke.colsize!(fig.layout, 2, Mke.Relative(0.12)); Mke.colsize!(fig.layout, 4, Mke.Relative(0.12))
Mke.colgap!(fig.layout, 6); Mke.colgap!(fig.layout, 2, 16)   # keep the two schemes apart

Mke.Legend(fig[2, 1:4], [Mke.MarkerElement(; marker_kw(ARM_STYLE[a])..., markersize=6)
                         for a in reverse(SHOWN)],
           [ARM_STYLE[a].label for a in reverse(SHOWN)],
           orientation=:horizontal, tellwidth=false)
Mke.rowgap!(fig.layout, 3)

nrep = maximum(summ.k)
println("targets drawn: ", length(targets), " of ", length(LHI) + length(PAR), " | repeats per cell: ", nrep)
save_figure(fig, STEM)
