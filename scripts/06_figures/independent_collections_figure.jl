# Fig 5: COMADRE and basal metabolic rate
#
# Prints sample sizes and the Delta R^2 summary for the caption.
# Output: figures/Fig5_independent_collections.{pdf,png}

include(joinpath(@__DIR__, "..", "..", "config.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "figure_theme.jl"))
using CSV, DataFrames, Statistics, Printf

const RES = RESULTS_DIR
const OUTDIR = FIGURE_DIR

# (key, file, target, label); groups listed top to bottom
const GROUPS = [
    "COMADRE" => [
        # notation of Healy et al. 2019 where they define the trait (T, L_alpha);
        # e_0 is life expectancy at birth, by analogy with their e_{L_alpha};
        # omega (age at which l_x < 0.01) has no counterpart there
        ("c_le", "comadre_comparison.csv", "life_expectancy", L"e_0"),
        ("c_lo", "comadre_comparison.csv", "longevity", L"\omega"),
        ("c_gt", "comadre_comparison.csv", "generation_time", L"T"),
        ("c_ma", "comadre_comparison.csv", "maturity_age", L"L_\alpha")],
    # B basal metabolic rate, M body mass, b allometric slope fitted per fold;
    # the database is named in the group header, not on every row
    "Basal metabolic rate, AnAge" => [
        ("a_b", "bmr_comparison.csv", "log_bmr", L"\log B"),
        ("a_m", "bmr_comparison.csv", "mass_corrected", L"\log B - b \log M")],
    "Basal metabolic rate, Genoud et al." => [
        ("g_b", "bmr_genoud_comparison.csv", "log_bmr", L"\log B"),
        ("g_m", "bmr_genoud_comparison.csv", "mass_corrected", L"\log B - b \log M")],
]
const SEQ_ARMS = ["Mito k-mer GBM"]
const STYLE = Dict(
    "PGLS-lambda"    => ARM_STYLE["PGLS-lambda"],
    "PGLS+PC"        => (color=BLUE, marker=:circle, fill=SURFACE, label="PGLS-λ + k-mer PCs"),
    "PhyloNN1"       => ARM_STYLE["PhyloNN1"],
    "Mito k-mer GBM" => (color=ORANGE, marker=:diamond, label="Mitogenome k-mer GBM"),
)
const SHOWN = ["Mito k-mer GBM", "PhyloNN1", "PGLS+PC", "PGLS-lambda"]
const SCHEMES = ["RandomCV" => "Random cross-validation", "FamilyCV" => "Family-blocked cross-validation"]
const XMIN = -0.4

signed_rank(d) = begin   # exact two-sided Wilcoxon signed-rank p
    d = filter(!iszero, d); n = length(d); a = abs.(d); ord = sortperm(a); r = zeros(n); i = 1
    while i <= n
        j = i; while j < n && a[ord[j+1]] == a[ord[i]]; j += 1; end
        r[ord[i:j]] .= (i + j) / 2; i = j + 1
    end
    W = round(Int, sum(r[d .> 0])); tot = n * (n + 1) ÷ 2; c = zeros(tot + 1); c[1] = 1
    for k in 1:n, s in tot:-1:k; c[s+1] += c[s-k+1]; end
    min(1.0, 2min(sum(c[1:W+1]), sum(c[W+1:end])) / 2.0^n)
end

data = Dict(f => CSV.read(joinpath(RES, f), DataFrame)[:, [:target, :arm, :scheme, :seed, :n, :r2]]
            for f in unique(r[2] for (_, g) in GROUPS for r in g))
for d in values(data)   # family-blocked seed 301 is excluded, as in the AmP analyses
    filter!(r -> !(r.scheme == "FamilyCV" && r.seed == 301), d)
end
function cell(row, arm, sch)
    _, f, t, _ = row
    v = filter(r -> r.target == t && r.arm == arm && r.scheme == sch, data[f]).r2
    isempty(v) ? (NaN, NaN) : (mean(v), std(v))
end
nof(row) = first(filter(r -> r.target == row[3], data[row[2]]).n)

# y positions, bottom-up: BMR rows, a gap, COMADRE rows
GAP = 1.2; ypos = Dict{String,Float64}(); rows = Any[]; heads = Tuple{String,Float64}[]
ycur = Ref(0.0)
for (gname, g) in reverse(GROUPS)
    for row in reverse(g); ycur[] += 1; ypos[row[1]] = ycur[]; push!(rows, row); end
    push!(heads, (gname, ycur[] + 0.45)); ycur[] += GAP
end
ymax = ycur[] - GAP + 1.4
yt = ([ypos[r[1]] for r in rows], [r[4] for r in rows])

paper_theme!()
fig = figure(width=:double, height_cm=2.6 + 0.55 * length(rows))
for (col, (sch, title)) in enumerate(SCHEMES)
    ax = Mke.Axis(fig[1, 2col-1]; title=title, xlabel="R²", yticks=yt, xticks=[0.0, 0.5, 1.0],
                  limits=((XMIN, 1.0), (0.3, ymax)))
    col > 1 && Mke.hideydecorations!(ax, ticks=false)
    Mke.vlines!(ax, [0.0]; color=MUTED, linewidth=0.6)
    for a in SHOWN, row in rows
        m, s = cell(row, a, sch); isfinite(m) || continue
        st = STYLE[a]; yy = ypos[row[1]]
        if m < XMIN
            Mke.scatter!(ax, [XMIN + 0.015], [yy]; marker=:ltriangle, color=st.color, markersize=5)
            continue
        end
        Mke.rangebars!(ax, [yy], [max(m - s, XMIN)], [min(m + s, 1.0)]; direction=:x, color=st.color, linewidth=0.8)
        Mke.scatter!(ax, [m], [yy]; marker_kw(st)...)
    end
    col == 1 && for (h, yy) in heads
        Mke.text!(ax, XMIN + 0.01, yy; text=h, align=(:left, :bottom), color=INK_2, fontsize=7)
    end
    d = [cell(r, "PGLS-lambda", sch)[1] - maximum(cell(r, a, sch)[1] for a in SEQ_ARMS) for r in rows]
    p = signed_rank(d)
    axd = Mke.Axis(fig[1, 2col]; xlabel="ΔR²", yticks=yt, title=" ",
                   xticks=Mke.WilkinsonTicks(3, k_min=2, k_max=3),
                   limits=((min(-0.05, minimum(d) - 0.05), max(0.05, maximum(d) + 0.05)), (0.3, ymax)))
    Mke.hideydecorations!(axd, ticks=false)
    Mke.vlines!(axd, [0.0]; color=MUTED, linewidth=0.6)
    Mke.scatter!(axd, d, [ypos[r[1]] for r in rows]; color=INK, marker=:circle, markersize=5)
    println(sch, " caption: ", @sprintf("%d/%d ahead, median %+.2f, p = %.3f",
              count(>(0), d), length(d), median(d), p))
    println(sch, ": ", join([@sprintf("%s %+.3f", r[1], x) for (r, x) in zip(rows, d)], ", "))
end
Mke.colsize!(fig.layout, 2, Mke.Relative(0.12)); Mke.colsize!(fig.layout, 4, Mke.Relative(0.12))
Mke.colgap!(fig.layout, 6); Mke.colgap!(fig.layout, 2, 16)
Mke.Legend(fig[2, 1:4], [Mke.MarkerElement(; marker_kw(STYLE[a])..., markersize=6) for a in reverse(SHOWN)],
           [STYLE[a].label for a in reverse(SHOWN)]; orientation=:horizontal, tellwidth=false, nbanks=1)
Mke.rowgap!(fig.layout, 3)
save_figure(fig, "Fig5_independent_collections"; dir=OUTDIR)
