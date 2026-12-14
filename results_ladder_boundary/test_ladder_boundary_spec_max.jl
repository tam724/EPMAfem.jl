include(joinpath(@__DIR__, "../ladder_full_impl.jl"))
include(joinpath(@__DIR__, "../scripts/grid_gen.jl"))

# # # compute a single solution for visualization (gaussian testcase)

# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.5, max_res=0.05, filepath=joinpath(@__DIR__, "mesh_spec_0.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.4, max_res=0.04, filepath=joinpath(@__DIR__, "mesh_spec_1.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.3, max_res=0.03, filepath=joinpath(@__DIR__, "mesh_spec_2.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.2, max_res=0.02, filepath=joinpath(@__DIR__, "mesh_spec_3.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.1, max_res=0.01, filepath=joinpath(@__DIR__, "mesh_spec_4.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5), min_res=1, max_res=1, filepath="/tmp/tmp_msh.msh")

# model = CartesianDiscreteModel((-1.5, 1.5, -1.5, 1.5), (80, 80); isperiodic=(true, true))
results = Dict()
init_angle = π/4
init_pos = (z=-1/sqrt(2), x=3/2 - 1/sqrt(2))
gaussian(x; σ=0.1, μ=(z=0.0, x=0.0)) = 1/(2π*σ^2)*exp(-1/(2σ^2)*((x[1]-μ.z)^2 + (x[2]-μ.x)^2))
gaussian(; σ=0.1, μ=(z=0.0, x=0.0)) = x -> gaussian(x; σ=σ, μ=μ)

for NN in [11, 31, 51]
    for mesh_id in [0, 1, 2, 3, 4]
        for max_spec in [:spec, :max]
            model = DiscreteModelFromFile(joinpath(@__DIR__, "mesh_spec_$(mesh_id).msh"))
            hierarchy_variant = :L2_Hdiv_H1_H1
            bcs = max_spec == :spec ? [Specular(:left), Specular(:right), Specular(:bottom), Specular(:top)] : [Maxwell(:left, 1.0), Maxwell(:right, 1.0), Maxwell(:bottom, 1.0), Maxwell(:top, 1.0)]
            spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)

            M = assemble_mass_matrix(spaces, gridap_args)
            B = assemble_transport_matrix(hierarchy_variant, spaces, gridap_args)
            D = assemble_boundary_matrix(hierarchy_variant, bcs, spaces, gridap_args)
            X_tr = B + D

            N_t = 299
            Δt = 1.0 / N_t
            # implicit midpoint
            A = (M/Δt + X_tr/2)
            C = (M/Δt - X_tr/2)

            dx = gridap_args[2]


            u = let
                u = zeros(n_variables(spaces))
                # M0 = assemble_mass_matrix_part(spaces[0], gridap_args)
                # u0 = M0 \ assemble_vector(v -> ∫(gaussian * v)dx, spaces[0].V)
                # u[n_variables_range(spaces, 0)] .= u0
                for i in 0:PN(spaces)
                    Mi = assemble_mass_matrix_part(spaces[i], gridap_args)
                    # init_pos = (z=0.0, x=0.5)
                    if i == 0
                        vali = CircularHarmonic(0, 0)(VectorValue(cos(init_angle), sin(init_angle)))
                        ui = Mi \ assemble_vector(v -> ∫(gaussian(μ=init_pos) * v * vali)dx, spaces[i].V)
                    else
                        vali0 = CircularHarmonic(i, 0)(VectorValue(cos(init_angle), sin(init_angle)))
                        vali1 = CircularHarmonic(i, 1)(VectorValue(cos(init_angle), sin(init_angle)))
                        ui = Mi \ assemble_vector(v -> ∫(gaussian(μ=init_pos) * val0(v) * vali0 + gaussian(μ=init_pos) * val1(v) * vali1)dx, spaces[i].V)
                    end
                    u[n_variables_range(spaces, i)] .= ui
                end
                u
            end

            b = zeros(n_variables(spaces))
            solver = MKLPardisoSolver()

            set_phase!(solver, 12) # analysis/numerical_factorization
            fix_iparm!(solver, :N)
            Pardiso.pardiso(solver, u, A, C*u)

            mass = zeros(2*N_t+1)
            energy = zeros(2*N_t + 1)

            u0 = u[n_variables_range(spaces, 0)]
            # this is integrated against 1/sqrt(2\pi) over [0, 2π]
            m_test = assemble_vector(v -> ∫(v*sqrt(2π))dx, spaces[0].V)
            mass[1] = dot(u0, m_test)
            energy[1] = dot(u, M, u)

            for i in 1:(2*N_t) # N_t*2
                @show i
                rhs = C*u + b

                set_phase!(solver, 33) # solve/iterative_refinement
                fix_iparm!(solver, :N)
                Pardiso.pardiso(solver, u, A, rhs)
                u0 = u[n_variables_range(spaces, 0)]
                mass[i+1] = dot(u0, m_test)
                energy[i+1] = dot(u, M, u)
            end
            set_phase!(solver, -1) # release internal memory
            Pardiso.pardiso(solver)

            results[(NN, max_spec, mesh_id)] = (copy(u), copy(mass), copy(energy))
            serialize(joinpath(@__DIR__, "results_max_spec.jls"), results)
        end
    end
end

results = deserialize(joinpath(@__DIR__, "results_max_spec.jls"))

function sample_sol(spec_max, t=0.0)
    d = rand(MvNormal([init_pos...], 0.1))
    v = [cos(init_angle), sin(init_angle)]
    # compute distance to first boundary
    δt = abs(1.5 - d[2])/v[2]
    if t > δt
        d = d + δt*v
        if spec_max == :spec
            # specular
            v = [v[1], -v[2]]
        else
            # diffuse
            θ = -π/2 + asin(2*rand() - 1)
            v = [cos(θ), sin(θ)]
        end
        t = t - δt
    end
    return d + t*v
end

N_samples = 5000000
z = zeros(N_samples)
x = zeros(N_samples)

for i in 1:N_samples
    pos = sample_sol(:spec, 2.0)
    z[i] = pos[1]
    x[i] = pos[2]
end


begin
    mesh_id = 4
    max_spec = :spec
    NN = 51
    u, mass, energy = results[(NN, max_spec, mesh_id)]
    model = DiscreteModelFromFile(joinpath(@__DIR__, "mesh_spec_$(mesh_id).msh"))
    hierarchy_variant = :L2_Hdiv_H1_H1
    bcs = max_spec == :spec ? [Specular(:left), Specular(:right), Specular(:bottom), Specular(:top)] : [Maxwell(:left, 1.0), Maxwell(:right, 1.0), Maxwell(:bottom, 1.0), Maxwell(:top, 1.0)]
            spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)
    spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)

    f = interpolable_deg(spaces, 0, u)
    heatmap(-1.5:0.001:1.5, -1.5:0.001:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 17))
    ch = CircularHarmonic(0, 0)
    g0 = gaussian(μ=init_pos)(VectorValue(init_pos.z, init_pos.x))
    contour!(-1.5:0.001:1.5, -1.5:0.001:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig(joinpath(@__DIR__, "pure_transport_L2hdiv_spec.png"))

    plot(range(0, 2, length(mass)), mass ./ mass[1], label="total mass")
    plot!(range(0, 2, length(mass)), energy ./ energy[1], label="total L2 energy", ls=:dash)
    ylims!(-0.1, 1.1)
    xlabel!("t")
    plot!(size=(400, 300), dpi=1000, fontfamily="Computer Modern", legend=:bottomleft)
end

begin
    heatmap(-1.5:0.1:1.5, -1.5:0.1:1.5, (x, y) -> 0.0, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 17))
    histogram2d!(z, x, normalize=true, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet)
    contour!(-1.5:0.01:1.5, -1.5:0.01:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig(joinpath(@__DIR__, "pure_transport_L2hdiv_spec_mc.png"))
end

for i in 1:N_samples
    pos = sample_sol(:max, 2.0)
    z[i] = pos[1]
    x[i] = pos[2]
end

begin
    mesh_id = 4
    max_spec = :max
    NN = 51
    u, mass, energy = results[(NN, max_spec, mesh_id)]
    model = DiscreteModelFromFile(joinpath(@__DIR__, "mesh_spec_$(mesh_id).msh"))
    hierarchy_variant = :L2_Hdiv_H1_H1
    bcs = max_spec == :spec ? [Specular(:left), Specular(:right), Specular(:bottom), Specular(:top)] : [Maxwell(:left, 1.0), Maxwell(:right, 1.0), Maxwell(:bottom, 1.0), Maxwell(:top, 1.0)]
            spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)
    spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)

    f = interpolable_deg(spaces, 0, u)
    heatmap(-1.5:0.001:1.5, -1.5:0.001:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 2))
    ch = CircularHarmonic(0, 0)
    g0 = gaussian(μ=init_pos)(VectorValue(init_pos.z, init_pos.x))
    contour!(-1.5:0.001:1.5, -1.5:0.001:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig(joinpath(@__DIR__, "pure_transport_L2hdiv_max.png"))

    plot(range(0, 2, length(mass)), mass ./ mass[1], label="total mass")
    plot!(range(0, 2, length(mass)), energy ./ energy[1], label="total L2 energy", ls=:dash)
    ylims!(-0.1, 1.1)
    plot!(size=(400, 300), dpi=1000, fontfamily="Computer Modern", legend=:bottomleft)
    xlabel!("t")
    savefig(joinpath(@__DIR__, "pure_transport_L2hdiv_max_mass_energy.png"))
end

begin
    heatmap(-1.5:0.1:1.5, -1.5:0.1:1.5, (x, y) -> 0.0, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 2))
    histogram2d!(z, x, normalize=true, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet)
    contour!(-1.5:0.01:1.5, -1.5:0.01:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig(joinpath(@__DIR__, "pure_transport_L2hdiv_max_mc.png"))
end

# f = interpolable_deg(spaces, 0, u)
# multiply f by sqrt(2π) to get the angular integral
# begin
#     heatmap(-1.5:0.005:1.5, -1.5:0.005:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)
#     # scatter!([init_pos.z], [init_pos.x], color=:black, label=nothing)
#     # plot!([init_pos.z, 0.0, 0.75], [0.75, 1.5, 0.75], color=:black, ls=:dash, label=nothing)
#     # title!("Vacuum")
#     # plot!(size=(315, 300), dpi=1000, fontfamily="Computer Modern")
#     # savefig("results_temp_bcs_ladder/specular.png")
# end

# begin
#     heatmap(-1.5:0.005:1.5, -1.5:0.005:1.5, (x, y) -> analytic_solution(VectorValue(x, y), 3.0), aspect_ratio=:equal, cmap=:jet)
#     plot!(size=(315, 300), dpi=1000, fontfamily="Computer Modern")
#     savefig("results_Hdiv_boundary/gaussian_isotropic_reference/t_3.png")
# end

