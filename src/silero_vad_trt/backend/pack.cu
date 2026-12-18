extern "C" __global__ void pack_frames(
    const long long* metadata, float* output, int batch, int frames
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * frames * INPUT_SAMPLES) return;

    int lane = index / (frames * INPUT_SAMPLES);
    int frame = (index / INPUT_SAMPLES) % frames;
    const long long* recording = metadata + 3 * lane;
    const float* audio = reinterpret_cast<const float*>(recording[0]);
    long long offset = recording[2] + frame * FRAME_SAMPLES
        + index % INPUT_SAMPLES - CONTEXT_SAMPLES;
    output[index] = (offset >= 0 && offset < recording[1]) ? audio[offset] : 0.0f;
}
