<script lang="ts">
	import { resolve } from '$app/paths';
	import { beforeNavigate, refreshAll } from '$app/navigation';
	import { Check, RotateCcw, Save } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import PageHeader from '#lib/components/page-header.svelte';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import JsonEditor from '#lib/components/json-editor.svelte';
	import { configurationSchema, normalizeConfig } from '#lib/configuration.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { getSettings, saveSettings } from '#lib/remote/settings.remote.ts';

	const initial = await getSettings();
	let opened = $state(initial);
	let draft = $state(initial);
	let busy = $state(false);
	let failure = $state('');
	let message = $state('');
	const dirty = $derived(draft !== opened);
	const validation = $derived.by(() => {
		try {
			normalizeConfig(JSON.parse(draft));
			return '';
		} catch (cause) {
			return errorMessage(cause, 'Enter valid JSON.');
		}
	});
	const discards = () => !dirty || window.confirm('Discard unsaved JSON changes?');

	beforeNavigate(({ cancel, willUnload, shallow, type }) => {
		if (shallow && type === 'goto') return;
		if (dirty && (willUnload || !discards())) cancel();
	});
	async function run(action: () => Promise<void>, failed: string) {
		busy = true;
		failure = '';
		message = '';
		try {
			await action();
		} catch (cause) {
			failure = errorMessage(cause, failed);
		} finally {
			busy = false;
		}
	}
	async function load() {
		await refresh(getSettings());
		opened = await getSettings();
		draft = opened;
	}
	const discard = () => discards() && run(load, 'Could not load settings.');
	const save = () =>
		run(async () => {
			await saveSettings({ text: draft, opened });
			await load();
			message = 'Settings saved.';
			await refreshAll();
		}, 'Could not save settings.');
</script>

<section class="page max-w-6xl">
	<PageHeader
		back={{ href: resolve('settings'), label: 'Settings' }}
		title="Advanced"
		description="Everything the presets decide for you, as JSON: thresholds, prompts, delivery and the detection engine. Changes are checked before they are saved."
	/>

	<div class="flex min-w-0 flex-col gap-4">
		<JsonEditor bind:value={draft} schema={configurationSchema} readonly={busy} />
		{#if validation}
			<Alert.Root variant="destructive">
				<Alert.Title>Correct the JSON before saving</Alert.Title>
				<Alert.Description>
					<p class="break-words whitespace-pre-wrap">{validation}</p>
				</Alert.Description>
			</Alert.Root>
		{/if}
		{#if failure}
			<Alert.Root variant="destructive">
				<Alert.Title>Settings need attention</Alert.Title>
				<Alert.Description>{failure}</Alert.Description>
			</Alert.Root>
		{/if}
		<div class="flex flex-wrap items-center gap-3">
			<Button disabled={busy || !dirty || Boolean(validation)} onclick={save}>
				<Save data-icon="inline-start" aria-hidden="true" />{busy ? 'Please wait…' : 'Save'}
			</Button>
			<Button variant="outline" disabled={busy || !dirty} onclick={discard}>
				<RotateCcw data-icon="inline-start" aria-hidden="true" />Discard changes
			</Button>
			<p class="flex items-center gap-1.5 text-sm text-muted-foreground" role="status">
				{#if !validation}<Check class="size-4" aria-hidden="true" />{/if}
				{validation ? 'Invalid JSON' : dirty ? 'Valid · Unsaved changes' : message || 'Valid JSON'}
			</p>
		</div>
	</div>
</section>
