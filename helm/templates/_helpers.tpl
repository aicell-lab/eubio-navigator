{{/*
Expand the name of the chart.
*/}}
{{- define "navigator.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "navigator.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart label.
*/}}
{{- define "navigator.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels.
*/}}
{{- define "navigator.labels" -}}
helm.sh/chart: {{ include "navigator.chart" . }}
{{ include "navigator.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels.
*/}}
{{- define "navigator.selectorLabels" -}}
app.kubernetes.io/name: {{ include "navigator.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Resolve the secret name: use existingSecret if provided, else the chart-managed one.
*/}}
{{- define "navigator.secretName" -}}
{{- if .Values.existingSecret.name }}
{{- .Values.existingSecret.name }}
{{- else }}
{{- include "navigator.fullname" . }}
{{- end }}
{{- end }}

{{/*
Key name for OPENAI_API_KEY inside the secret.
*/}}
{{- define "navigator.openaiApiKeyKey" -}}
{{- if .Values.existingSecret.name }}
{{- .Values.existingSecret.openaiApiKeyKey }}
{{- else }}
openai-api-key
{{- end }}
{{- end }}

{{/*
Key name for JWT_PUBLIC_KEY inside the secret.
*/}}
{{- define "navigator.jwtPublicKeyKey" -}}
{{- if .Values.existingSecret.name }}
{{- .Values.existingSecret.jwtPublicKeyKey }}
{{- else }}
jwt-public-key
{{- end }}
{{- end }}

{{/*
Image tag — defaults to appVersion.
*/}}
{{- define "navigator.imageTag" -}}
{{- .Values.image.tag | default .Chart.AppVersion }}
{{- end }}
