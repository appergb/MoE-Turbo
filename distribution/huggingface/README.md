# MoE-Turbo public resources

This directory is the upload-ready public resource bundle for the MoE-Turbo
Windows provider. It contains API endpoint metadata and model download indexes.
It deliberately does not contain model weights, access tokens, local account
files, or Windows machine credentials.

## API resources

The provider exposes local streaming endpoints for the public OpenAI,
Anthropic, and Gemini protocols. The canonical contracts remain in
[`docs/architecture/CONTRACTS.md`](https://github.com/appergb/MoE-Turbo/blob/main/docs/architecture/CONTRACTS.md).
The version-pinned SDKs are listed in `api-endpoints.json`.

## Model downloads

`model-resources.json` points to the official Qwen4-35B-A3B repository and its
mirror-domain equivalent. The default community Heretic-v3 GGUF remains a
separate upstream asset selected by the local manifest. MoE-Turbo verifies
every downloaded file against the pinned revision and SHA-256 before loading.

The mirror form is equivalent to the Hugging Face URL with the host changed to
`hf-mirror.com`. It is an access path, not a second copy of the model.

## Upload

From this repository, a Hugging Face maintainer can upload the directory as a
small dataset or model resource repository without uploading the multi-gigabyte
weights:

The published resource repository is
[`TRIPqing/moe-turbo-resources`](https://huggingface.co/TRIPqing/moe-turbo-resources).

```powershell
hf upload TRIPqing/moe-turbo-resources distribution/huggingface . --repo-type model
```

The same files are also shipped in the GitHub release assets. Model weights
remain on their original upstream repositories and retain their original
licenses.
