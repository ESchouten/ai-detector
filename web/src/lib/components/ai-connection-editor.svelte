<script lang="ts">
	import { untrack } from 'svelte';
	import { ExternalLink } from '@lucide/svelte';
	import ConfirmRemove from './confirm-remove.svelte';
	import SecretInput from './secret-input.svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { resolve } from '$app/paths';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import { AI_STUDIO_KEYS, GEMINI_MODELS } from '#lib/ai-check.ts';
	import { uniqueName, type WithId } from '#lib/configuration.ts';
	import type { AiConnection } from '#lib/schema.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import {
		deleteConnection,
		getConnections,
		saveConnection,
		testConnection
	} from '#lib/remote/ai-connections.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';

	let {
		initial,
		onSaved,
		onCancel

		/** Told the ID of the connection. */
	}: {
		initial?: WithId<AiConnection>;
		onSaved: (id: string) => void | Promise<void>;
		onCancel: () => void;
	} = $props();
	const connections = await getConnections();
	let name = $state(
		untrack(
			() =>
				initial?.name ??
				uniqueName(
					'Google Gemini',
					connections.map(({ name }) => name)
				)
		)
	);
	let key = $state(untrack(() => initial?.key ?? ''));
	const isGemini = $derived(
		!initial ||
			([initial.model].flat().every((model) => model.startsWith('gemini/')) &&
				!initial.url &&
				Boolean(initial.key?.trim()))
	);
	let busy = $state(false);
	let message = $state('');

	async function save(event: SubmitEvent) {
		event.preventDefault();
		busy = true;
		message = '';
		try {
			const { id, ...settings } = { id: undefined, model: GEMINI_MODELS, ...initial };
			const connection = {
				...settings,
				name: name.trim(),
				...(isGemini && { key: key.trim() })
			};
			await testConnection(connection);
			const saved = await saveConnection({ id, connection });
			await refresh(getConnections(), getDetectors());
			await onSaved(saved);
		} catch (cause) {
			message = errorMessage(cause, 'Could not save this connection.');
		} finally {
			busy = false;
		}
	}
	async function remove(id: string) {
		busy = true;
		message = '';
		try {
			await deleteConnection(id);
			await refresh(getConnections(), getDetectors());
			onCancel();
		} catch (cause) {
			message = errorMessage(cause, 'Could not remove this connection.');
		} finally {
			busy = false;
		}
	}
</script>

<form
	novalidate
	onsubmit={save}
	oninput={() => {
		message = '';
	}}
	class="flex flex-col gap-6"
>
	<Field.Group>
		{#if initial}
			<Field.Field class="max-w-md">
				<Field.Label for="ai-name">Connection name</Field.Label>
				<Input id="ai-name" bind:value={name} required disabled={busy} />
			</Field.Field>
		{/if}
		{#if isGemini}
			<ol class="flex list-decimal flex-col gap-3 pl-5 text-sm leading-relaxed">
				<li>
					Open Google AI Studio and copy or create an API key.
					<Button
						href={AI_STUDIO_KEYS}
						target="_blank"
						rel="noopener noreferrer"
						variant="outline"
						size="sm"
						class="mt-2 flex w-fit"
					>
						Open Google AI Studio<ExternalLink data-icon="inline-end" aria-hidden="true" />
					</Button>
				</li>
				<li>Paste the key below.</li>
			</ol>
			<Field.Field>
				<Field.Label for="ai-key">API key</Field.Label>
				<SecretInput id="ai-key" name="API key" bind:value={key} required disabled={busy} />
				<Field.Description>
					Kept on this computer. Clips of detected events are sent to Google to be checked.
				</Field.Description>
			</Field.Field>
			<p class="text-sm text-muted-foreground">
				Google offers a limited free tier. Quotas and billing depend on your project. <a
					href="https://ai.google.dev/gemini-api/docs/pricing"
					target="_blank"
					rel="noopener noreferrer"
					class="underline underline-offset-4"
				>
					Google’s pricing and data-use terms
				</a>.
			</p>
		{:else}
			<p class="text-sm text-muted-foreground">
				This connection uses custom settings. You can edit these in Advanced.
			</p>

			<Button href={resolve('advanced')} variant="outline" class="self-start">Open Advanced</Button>
		{/if}
	</Field.Group>
	<p class="text-sm leading-relaxed text-muted-foreground">
		The key is checked with a test image before it is saved. Detectors waiting for an AI check start
		using this connection. You can turn it off for each detector.
	</p>
	{#if message}
		<Alert.Root variant="destructive">
			<Alert.Title>Connection needs attention</Alert.Title>
			<Alert.Description>{message}</Alert.Description>
		</Alert.Root>
	{/if}
	<div class="flex flex-wrap gap-3">
		<Button type="submit" disabled={busy || (isGemini && !key.trim())}>
			{busy ? 'Connecting…' : 'Connect'}
		</Button>

		<Button onclick={onCancel} variant="outline" disabled={busy}>Cancel</Button>
	</div>
</form>
{#if initial}
	{const connection = $derived(initial)}
	<!-- Outside the form, so its gap does not reach here. -->
	<div class="mt-6">
		<ConfirmRemove
			trigger="Remove this connection…"
			title={`Remove “${connection.name}”?`}
			description="A detector that uses this connection must be given another one, or none, first."
			keep="Keep connection"
			confirm="Remove connection"
			disabled={busy}
			onConfirm={() => remove(connection.id)}
		/>
	</div>
{/if}
