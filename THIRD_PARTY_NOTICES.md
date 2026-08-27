# Third-party notices

The DS4 profile references the MIT-licensed public recipe:

https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark

The exact license text at the pinned recipe revision is preserved in
[the dedicated license file](THIRD_PARTY_LICENSES/MiaAI-Lab-DeepSeek-v4-Flash-DSpark-LICENSE).

The repository contains no copied source from that project. The model,
runtime image, and vLLM build are referenced as externally supplied artifacts
with immutable identifiers recorded in the profile.

No third-party source code is vendored in this repository. Runtime
dependencies are installed from their package indexes by the locked `uv.lock`
file and retain their upstream licenses.
