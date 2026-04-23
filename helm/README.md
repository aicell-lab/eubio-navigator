# Navigator Helm Chart

Deploys the Euro-BioImaging AI Research Navigator backend on Kubernetes.

## Prerequisites

- Kubernetes 1.25+
- Helm 3.10+
- A container image pushed to a registry (see [Building the image](#building-the-image))
- An OpenAI API key
- The EAP JWT RS256 public key PEM

## Building the image

```bash
cd navigator/   # repository root of the navigator module

docker build -t ghcr.io/<your-org>/eubio-navigator:0.2.0 .
docker push     ghcr.io/<your-org>/eubio-navigator:0.2.0
```

## Installing the chart

### Option A — inline secrets (quick test only, not for production)

```bash
helm install navigator ./helm \
  --set image.repository=ghcr.io/<your-org>/eubio-navigator \
  --set image.tag=0.2.0 \
  --set secrets.openaiApiKey="sk-..." \
  --set-file secrets.jwtPublicKey=keys/jwt_public_key.pem \
  --set config.corsOrigins="https://eap.eurobioimaging.eu"
```

### Option B — existing Kubernetes Secret (recommended for production)

Create the secret first:

```bash
kubectl create secret generic navigator-secrets \
  --from-literal=openai-api-key="sk-..." \
  --from-file=jwt-public-key=keys/jwt_public_key.pem
```

Then install referencing that secret:

```bash
helm install navigator ./helm \
  --set image.repository=ghcr.io/<your-org>/eubio-navigator \
  --set image.tag=0.2.0 \
  --set existingSecret.name=navigator-secrets \
  --set config.corsOrigins="https://eap.eurobioimaging.eu"
```

### Option C — custom values file

```bash
cp helm/values.yaml my-values.yaml
# Edit my-values.yaml as needed
helm install navigator ./helm -f my-values.yaml
```

## Configuration Reference

| Value | Default | Description |
|---|---|---|
| `image.repository` | `ghcr.io/aicell-lab/eubio-navigator` | Container image |
| `image.tag` | chart `appVersion` | Image tag |
| `image.pullPolicy` | `IfNotPresent` | Pull policy |
| `replicaCount` | `1` | Number of replicas |
| `config.openaiModel` | `gpt-4o-mini` | OpenAI model |
| `config.corsOrigins` | `http://localhost:3000` | Allowed CORS origins (comma-separated) |
| `config.logLevel` | `info` | Log level |
| `config.port` | `8001` | Container port |
| `existingSecret.name` | `""` | Use a pre-existing Secret |
| `existingSecret.openaiApiKeyKey` | `openai-api-key` | Key inside existing secret for OpenAI key |
| `existingSecret.jwtPublicKeyKey` | `jwt-public-key` | Key inside existing secret for JWT key |
| `secrets.openaiApiKey` | `""` | OpenAI key (chart-managed secret) |
| `secrets.jwtPublicKey` | `""` | JWT public key PEM (chart-managed secret) |
| `service.type` | `ClusterIP` | Kubernetes service type |
| `service.port` | `80` | Service port |
| `ingress.enabled` | `false` | Enable Ingress |
| `ingress.className` | `""` | Ingress class |
| `ingress.hosts` | see values.yaml | Ingress host rules |
| `ingress.tls` | `[]` | TLS config |
| `resources.requests.cpu` | `250m` | CPU request |
| `resources.requests.memory` | `256Mi` | Memory request |
| `resources.limits.cpu` | `1000m` | CPU limit |
| `resources.limits.memory` | `512Mi` | Memory limit |
| `autoscaling.enabled` | `false` | Enable HPA |
| `autoscaling.minReplicas` | `1` | HPA min |
| `autoscaling.maxReplicas` | `3` | HPA max |

## Enabling Ingress (nginx + cert-manager)

```yaml
# my-values.yaml
ingress:
  enabled: true
  className: nginx
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
  hosts:
    - host: navigator.eap.eurobioimaging.eu
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: navigator-tls
      hosts:
        - navigator.eap.eurobioimaging.eu
```

## Upgrading

```bash
helm upgrade navigator ./helm -f my-values.yaml
```

## Uninstalling

```bash
helm uninstall navigator
# If you created the secret manually:
kubectl delete secret navigator-secrets
```

## How secrets are handled

The JWT public key is mounted as a read-only file at `/app/keys/jwt_public_key.pem` inside the container via a Kubernetes `Secret` volume. The `OPENAI_API_KEY` is injected as an environment variable from the same secret. Neither value is stored in the ConfigMap.

```
Secret (navigator-secrets)
  ├── openai-api-key  →  env var OPENAI_API_KEY
  └── jwt-public-key  →  volume mount /app/keys/jwt_public_key.pem (read-only)
```
