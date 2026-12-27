<script lang="ts">
	import { untrack } from 'svelte';
	import { Copy, ExternalLink } from '@lucide/svelte';
	import ConfirmRemove from './confirm-remove.svelte';
	import ErrorAlert from './error-alert.svelte';
	import SecretInput from './secret-input.svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { resolve } from '$app/paths';
	import { AI_STUDIO_KEYS, GEMINI_MODELS } from '#lib/ai-check.ts';
	import { uniqueName, type WithId } from '#lib/configuration.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import type { AiConnection } from '#lib/schema.ts';
	import { refresh } from '#lib/remote-calls.ts';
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
	}: {
		initial?: WithId<AiConnection>;
		/** Told the ID of the connection. */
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
	const saving = new Attempt();

	const save = () =>
		saving.run(async () => {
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
		}, 'Could not save this connection.');
	const remove = (id: string) =>
		saving.run(async () => {
			await deleteConnection(id);
			await refresh(getConnections(), getDetectors());
			onCancel();
		}, 'Could not remove this connection.');
</script>

<form
	novalidate
	onsubmit={(event) => {
		event.preventDefault();
		void save();
	}}
	oninput={() => {
		saving.error = '';
	}}
	class="flex flex-col gap-6"
>
	<Field.Group>
		{#if initial}
			<Field.Field class="max-w-md">
				<Field.Label for="ai-name">Connection name</Field.Label>
				<Input id="ai-name" bind:value={name} required disabled={saving.pending} />
			</Field.Field>
		{/if}
		{#if isGemini}
			<ol class="flex list-decimal flex-col gap-3 pl-5 text-sm leading-relaxed">
				<li>
					Open Google AI Studio and sign in with a Google account. The first time, accept the terms.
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
				<li>
					Choose the copy icon to the right of your key.
					<!-- The key as Google shows it, which is in English in every language. -->
					<!-- @wc-ignore -->
					<span
						aria-hidden="true"
						class="my-2 flex max-w-xs items-center justify-between rounded-lg border bg-background px-4 py-3 leading-tight select-none"
					>
						<span>
							<span class="block font-medium">…a1B2</span>
							<span class="text-xs text-muted-foreground">Default Gemini API Key</span>
						</span>
						<span class="rounded-full p-2 ring-2 ring-primary"><Copy class="size-4" /></span>
					</span>
					<span>
						No key in the list yet? First choose <strong>Create API key</strong>, then
						<strong>Create key</strong>.
					</span>
				</li>
				<li>Paste the key below.</li>
			</ol>
			<Field.Field>
				<Field.Label for="ai-key">API key</Field.Label>
				<SecretInput
					id="ai-key"
					name="API key"
					bind:value={key}
					required
					disabled={saving.pending}
				/>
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
	<ErrorAlert title="Connection needs attention" message={saving.error} />
	<div class="flex flex-wrap gap-3">
		<Button type="submit" disabled={saving.pending || (isGemini && !key.trim())}>
			{saving.pending ? 'Connecting…' : 'Connect'}
		</Button>

		<Button onclick={onCancel} variant="outline" disabled={saving.pending}>Cancel</Button>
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
			disabled={saving.pending}
			onConfirm={() => remove(connection.id)}
		/>
	</div>
{/if}
