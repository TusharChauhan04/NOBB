-- NeuralOrbit Brain schema (initial foundation)
-- Run only after Part 1 audit work is stable and the current Supabase schema is reviewed.
-- This migration is additive. It does not alter existing NeuralOrbit tables.

CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_configs (
    tenant_id uuid PRIMARY KEY,
    config jsonb NOT NULL,
    status text NOT NULL DEFAULT 'onboarding'
        CHECK (status IN ('onboarding', 'ready', 'paused')),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_sources (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    source_name text NOT NULL,
    source_type text NOT NULL,
    source_reference text,
    checksum text NOT NULL,
    status text NOT NULL DEFAULT 'processing'
        CHECK (status IN ('processing', 'ready', 'failed', 'deleted')),
    chunk_count integer NOT NULL DEFAULT 0,
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, tenant_id)
);
CREATE INDEX IF NOT EXISTS idx_no_brain_sources_tenant_status
    ON public.neuralorbit_brain_sources (tenant_id, status, created_at DESC);

-- vector has no fixed dimension at this stage because the embedding model is not final.
-- Add an HNSW/IVFFlat index after the embedding model and dimension are locked and benchmarked.
CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_chunks (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    source_id uuid NOT NULL,
    chunk_index integer NOT NULL,
    content text NOT NULL,
    embedding extensions.vector NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source_id, chunk_index),
    FOREIGN KEY (source_id, tenant_id)
        REFERENCES public.neuralorbit_brain_sources (id, tenant_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_no_brain_chunks_tenant_source
    ON public.neuralorbit_brain_chunks (tenant_id, source_id);

CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_decisions (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    user_id uuid NOT NULL,
    module text NOT NULL CHECK (module IN ('general', 'crm', 'marketing', 'website', 'shield')),
    question text NOT NULL,
    result jsonb NOT NULL,
    source_ids uuid[] NOT NULL DEFAULT '{}',
    model_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, tenant_id)
);
CREATE INDEX IF NOT EXISTS idx_no_brain_decisions_tenant_created
    ON public.neuralorbit_brain_decisions (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_actions (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    decision_id uuid NOT NULL,
    action_name text NOT NULL,
    arguments jsonb NOT NULL,
    reason text NOT NULL,
    risk text NOT NULL CHECK (risk IN ('low', 'medium', 'high')),
    status text NOT NULL CHECK (status IN ('proposed', 'approved', 'executing', 'executed', 'failed')),
    created_by uuid NOT NULL,
    approved_by uuid,
    execution_result jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (decision_id, tenant_id)
        REFERENCES public.neuralorbit_brain_decisions (id, tenant_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_no_brain_actions_tenant_status
    ON public.neuralorbit_brain_actions (tenant_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS public.neuralorbit_brain_learning_events (
    id uuid PRIMARY KEY,
    tenant_id uuid NOT NULL,
    user_id uuid NOT NULL,
    decision_id uuid NOT NULL,
    verdict text NOT NULL CHECK (verdict IN ('accepted', 'rejected', 'corrected')),
    reason text,
    outcome_reference text,
    outcome_verified boolean NOT NULL DEFAULT false,
    reward_reference text,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (decision_id, tenant_id)
        REFERENCES public.neuralorbit_brain_decisions (id, tenant_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_no_brain_learning_verified
    ON public.neuralorbit_brain_learning_events (tenant_id, outcome_verified, created_at DESC);

-- Tenant isolation. The backend repository sets app.tenant_id inside each transaction.
-- Explicit tenant_id filters are also used in every repository query.
DO $$
DECLARE
    table_name text;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'neuralorbit_brain_configs',
        'neuralorbit_brain_sources',
        'neuralorbit_brain_chunks',
        'neuralorbit_brain_decisions',
        'neuralorbit_brain_actions',
        'neuralorbit_brain_learning_events'
    ] LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY', table_name);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON public.%I', table_name);
        EXECUTE format(
            'CREATE POLICY tenant_isolation ON public.%I USING '
            '(tenant_id = NULLIF(current_setting(''app.tenant_id'', true), '''')::uuid) '
            'WITH CHECK (tenant_id = NULLIF(current_setting(''app.tenant_id'', true), '''')::uuid)',
            table_name
        );
    END LOOP;
END $$;
