function evaluate_flux(p::P, hf::NFVMLinearDiscretization{T}, ph::Int) where {P, T}
    p_l, p_r = cell_pair_pressures(p, hf, ph)
    q = linear_face_flux(p_l, p_r, p, hf, ph)
    return q
end

@inline function linear_face_flux(p_l, p_r, p::P, hf, ph) where {P}
    # Reference the dominant diagonal. This removes cancellation of absolute
    # pressures while retaining the weak two-point coefficient explicitly,
    # including its AD derivative across large permeability contrasts.
    if abs(hf.T_left) >= abs(hf.T_right)
        return hf.T_right * (p_r - p_l) + compute_r(p, hf, ph, p_l)
    else
        return hf.T_left * (p_l - p_r) + compute_r(p, hf, ph, p_r)
    end
end

function evaluate_flux(p::P, nfvm::NFVMNonLinearDiscretization, ph::Int; weights = nothing) where {P}
    L = nfvm.ft_left
    R = nfvm.ft_right

    p_l, p_r = cell_pair_pressures(p, nfvm, ph)
    # Fluxes from different side with different sign
    q_l, r_l = ntpfa_half_flux(p_l, p_r, p, L, ph)
    q_r, r_r = ntpfa_half_flux(p_l, p_r, p, R, ph, -1)

    if isnothing(weights)
        weights = nonlinear_flux_weights(r_l, r_r, nfvm.scheme)
    end
    μ_l, μ_r = weights
    return μ_l * q_l - μ_r * q_r
end

function nonlinear_flux_weights(p::P, nfvm::NFVMNonLinearDiscretization, ph::Int) where {P}
    r_l = compute_r(p, nfvm.ft_left, ph)
    r_r = -compute_r(p, nfvm.ft_right, ph)
    return nonlinear_flux_weights(r_l, r_r, nfvm.scheme)
end

function nonlinear_flux_weights(r_l, r_r, scheme::Symbol)
    if scheme == :ntpfa
        r_lw = r_l
        r_rw = r_r
    else
        # TODO: Double check this.
        r_lw = abs(r_l)
        r_rw = abs(r_r)
    end
    r_total = r_lw + r_rw
    # A dimensional cutoff makes the scheme depend on permeability units.
    if iszero_flux_weight(r_total)
        μ_l = μ_r = 0.5
    else
        μ_l = r_rw / r_total
        μ_r = r_lw / r_total
    end

    return (μ_l, μ_r)
end

iszero_flux_weight(x) = iszero(x)

function iszero_flux_weight(x::Jutul.ForwardDiff.Dual)
    # ForwardDiff.iszero also checks derivatives. Only the value selects weights.
    return iszero_flux_weight(Jutul.ForwardDiff.value(x))
end

@inline function ntpfa_half_flux(p_l, p_r, p::P, disc, ph) where {P}
    q = linear_face_flux(p_l, p_r, p, disc, ph)
    # Nonlinear weights still use the unshifted pressure remainder.
    r = compute_r(p, disc, ph)
    return (q, r)
end

@inline function ntpfa_half_flux(p_l, p_r, p::P, disc, ph, sgn) where {P}
    q, r = ntpfa_half_flux(p_l, p_r, p, disc, ph)
    return (sgn * q, sgn * r)
end


@inline function compute_r(p::AbstractVector{T}, hf::NFVMLinearDiscretization, ph::Int, reference = zero(T)) where {T}
    q = zero(T)
    for i in 1:length(hf.mpfa)
        @inbounds c, T_c = hf.mpfa[i]
        @inbounds q += (p[c] - reference) * T_c
    end
    return q
end

@inline function compute_r(p::AbstractMatrix{T}, hf::NFVMLinearDiscretization, ph::Int, reference = zero(T)) where {T}
    q = zero(T)
    for i in 1:length(hf.mpfa)
        @inbounds c, T_c = hf.mpfa[i]
        @inbounds q += (p[ph, c] - reference) * T_c
    end
    return q
end

@inline function compute_r(p::F, hf::NFVMLinearDiscretization, ph::Int, reference = zero(p(hf.left, ph))) where {F <: Function}
    q = zero(p(hf.left, ph))
    for (cell, coefficient) in hf.mpfa
        q += (p(cell, ph) - reference) * coefficient
    end
    return q
end

@inline function cell_pair_pressures(p::AbstractVector, hf, ph::Int)
    l, r = Jutul.cell_pair(hf)
    @inbounds p_l = p[l]
    @inbounds p_r = p[r]
    return (p_l, p_r)
end

@inline function cell_pair_pressures(p::F, hf, ph::Int) where {F <: Function}
    left, right = Jutul.cell_pair(hf)
    return (p(left, ph), p(right, ph))
end

Base.@propagate_inbounds @inline function cell_pair_pressures(p::AbstractMatrix, hf, ph::Int)
    l, r = Jutul.cell_pair(hf)
    @inbounds p_l = p[ph, l]
    @inbounds p_r = p[ph, r]
    return (p_l, p_r)
end

@inline function tpfa_flux(p_l, p_r, hf::NFVMLinearDiscretization)
    T_l = hf.T_left
    T_r = hf.T_right
    return T_l * p_l + T_r * p_r
end
