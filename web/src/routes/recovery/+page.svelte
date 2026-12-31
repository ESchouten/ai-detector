<script lang="ts">
	import { fromAction } from 'svelte/attachments';
	import { enhance } from '$app/forms';
	import { resolve } from '$app/paths';
	import { Download } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import BrandMark from '#lib/components/brand-mark.svelte';
	import RestoreBackup from '#lib/components/restore-backup.svelte';
	let { data, form } = $props();
</script>

<svelte:head><title>Recover settings · AI Detector</title></svelte:head>
<main class="mx-auto flex min-h-dvh max-w-lg flex-col justify-center gap-6 p-6">
	<BrandMark class="size-11 rounded-xl [&>svg]:size-6" />
	<div class="flex flex-col gap-2">
		<h1 class="text-2xl font-semibold tracking-tight">Recover settings</h1>
		<p class="leading-relaxed text-muted-foreground">
			Go back to the last settings AI Detector could read, or restore a backup. The current files
			are kept as copies for troubleshooting. Recordings are kept.
		</p>
	</div>
	{#if form?.message}
		<Alert.Root variant="destructive">
			<Alert.Title>Recovery did not finish</Alert.Title>
			<Alert.Description>{form.message}</Alert.Description>
		</Alert.Root>
	{/if}
	{#if data.available}
		<form method="POST" {@attach fromAction(enhance)}>
			<Button type="submit" size="lg">Restore saved settings</Button>
		</form>
	{:else}
		<p class="rounded-xl border bg-card px-4 py-3 text-sm leading-relaxed">
			There are no earlier settings here to go back to. Restore a backup, or ask for help with the
			diagnostics.
		</p>
	{/if}
	<div class="flex flex-wrap gap-3">
		<RestoreBackup next={resolve('')} />
		<Button href={resolve('logs/diagnostics')} variant="outline" download>
			<Download data-icon="inline-start" aria-hidden="true" />Download diagnostics
		</Button>
		<Button href={resolve('')} variant="ghost">Back to the app</Button>
	</div>
</main>
