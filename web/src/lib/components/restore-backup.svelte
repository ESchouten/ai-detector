<script lang="ts">
	import { ArchiveRestore } from '@lucide/svelte';
	import { Button, buttonVariants, type ButtonSize } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { errorMessage } from '#lib/remote-calls.ts';
	import { restoreBackup } from '#lib/remote/settings.remote.ts';

	let {
		next,
		size = 'default'
	}: {
		/** The page to open with the restored settings. */
		next: string;
		size?: ButtonSize;
	} = $props();
	const id = $props.id();
	let files = $state<FileList>();
	let restoring = $state(false);
	let message = $state('');

	async function restore(event: SubmitEvent) {
		event.preventDefault();
		const file = files?.[0];
		if (!file) return;
		restoring = true;
		message = '';
		try {
			await restoreBackup(new Uint8Array(await file.arrayBuffer()));
			// Everything can be different now, also the language, so load every page afresh.
			location.assign(next);
		} catch (cause) {
			restoring = false;
			message = errorMessage(cause, 'The backup could not be restored. Try again.');
		}
	}
</script>

<Dialog.Root>
	<Dialog.Trigger class={buttonVariants({ variant: 'outline', size })}>
		<ArchiveRestore data-icon="inline-start" aria-hidden="true" />Restore a backup
	</Dialog.Trigger>
	<Dialog.Content>
		<Dialog.Header>
			<Dialog.Title>Restore a backup</Dialog.Title>
			<Dialog.Description>
				The cameras, detectors and alert settings in the backup replace those here. Recordings stay.
			</Dialog.Description>
		</Dialog.Header>
		<form class="contents" onsubmit={restore}>
			<Field.Field data-invalid={message ? true : undefined}>
				<Field.Label for={id}>Backup file</Field.Label>
				<Input {id} type="file" accept=".zip,.json" required disabled={restoring} bind:files />
				{#if message}<Field.Error>{message}</Field.Error>{/if}
			</Field.Field>
			<Dialog.Footer>
				<Button type="submit" disabled={restoring}>{restoring ? 'Restoring…' : 'Restore'}</Button>
			</Dialog.Footer>
		</form>
	</Dialog.Content>
</Dialog.Root>
