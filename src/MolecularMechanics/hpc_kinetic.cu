// -*-c++-*-
#include <cmath>
#include "copyright.h"
#include "Accelerator/hybrid.h"
#include "Constants/hpc_bounds.h"
#include "Constants/symbol_values.h"
#include "Potential/energy_enumerators.h"
#include "hpc_kinetic.h"

namespace stormm {
namespace mm {

using card::Hybrid;
using card::HybridTargetLevel;
using energy::StateVariable;
using symbols::boltzmann_constant;

/// \brief Simple kernel for translating total kinetic energies in each system into temperatures.
///
/// \param dof  The number of degrees of freedom in each system, taken with consideration to
///             whether constraints apply
/// \param scw  Writeable abstract of the energy tracking object.  Kinetic energies are expected to
///             already have been computed.
__global__ __launch_bounds__(large_block_size, 1)
void kComputeTemperature(const int* dof, ScoreCardWriter scw) {
  int pos = threadIdx.x + (blockIdx.x * blockDim.x);
  while (pos < scw.system_count) {
    const size_t read_idx = (scw.data_stride * pos) + (int)(StateVariable::KINETIC);
    const size_t write_idx = (scw.data_stride * pos) + (int)(StateVariable::TEMPERATURE_ALL);
    const llint ike = scw.instantaneous_accumulators[read_idx];
    const double tmpr = 2.0 * (double)(ike) / ((double)(dof[pos]) * boltzmann_constant);
    scw.instantaneous_accumulators[write_idx] = __double2ll_rn(tmpr);
    pos += (blockDim.x * gridDim.x);
  }
}

//-------------------------------------------------------------------------------------------------
void launchTemperatureComputation(const AtomGraphSynthesis &poly_ag, ScoreCardWriter *scw,
                                  const bool use_constraints, const GpuDetails &gpu) {
  const Hybrid<int>& system_dof = (use_constraints) ? poly_ag.getConstrainedDegreesOfFreedom() :
                                                      poly_ag.getDegreesOfFreedom();
  const int* dof_ptr = system_dof.data(HybridTargetLevel::DEVICE);
  kComputeTemperature<<<gpu.getSMPCount(), large_block_size>>>(dof_ptr, *scw);
}

/// \brief Simple kernel for recording the unit cell volume of each system, as implied by the
///        inverse box-space transformation matrix, in the energy tracking object.
///
/// \param pssb  System borders and box transformations
/// \param scw   Writeable abstract of the energy tracking object
__global__ __launch_bounds__(large_block_size, 1)
void kComputeVolume(const PsSynthesisBorders pssb, ScoreCardWriter scw) {
  const int xfrm_stride = ((9 + warp_size_int - 1) / warp_size_int) * warp_size_int;
  int pos = threadIdx.x + (blockIdx.x * blockDim.x);
  while (pos < scw.system_count) {
    const size_t mtrx_ofs = static_cast<size_t>(xfrm_stride) * static_cast<size_t>(pos);
    const double vol = pssb.invu[mtrx_ofs] * pssb.invu[mtrx_ofs + 4] * pssb.invu[mtrx_ofs + 8];
    const size_t write_idx = (scw.data_stride * pos) + (int)(StateVariable::VOLUME);
    scw.instantaneous_accumulators[write_idx] = __double2ll_rn(fabs(vol) * scw.nrg_scale_lf);
    pos += (blockDim.x * gridDim.x);
  }
}

//-------------------------------------------------------------------------------------------------
void launchVolumeComputation(const PsSynthesisBorders &pssb, ScoreCardWriter *scw,
                             const GpuDetails &gpu) {
  kComputeVolume<<<gpu.getSMPCount(), large_block_size>>>(pssb, *scw);
}

} // namespace mm
} // namespace stormm
