<script lang="ts">
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import { Input } from '$lib/components/ui/input';
	import { canonicalName } from '$lib/individuals';
	import { errorMessage } from '$lib/remote-calls';
	import { renameIdentity } from '$lib/remote/identities.remote';

	let {
		name,
		allNames,
		onClose,
		onRenamed
	}: {
		name: string | null;
		allNames: string[];
		onClose: () => void;
		onRenamed: () => Promise<void>;
	} = $props();

	let renameTo = $state('');
	let saving = $state(false);
	let failure = $state('');

	$effect(() => {
		if (name !== null) {
			renameTo = name;
			failure = '';
		}
	});

	const otherNames = $derived(allNames.filter((item) => item !== name));
	const mergeTarget = $derived.by(() => {
		const trimmed = renameTo.trim();
		if (!name || !trimmed) return null;
		const matched = canonicalName(trimmed, otherNames);
		return otherNames.includes(matched) ? matched : null;
	});

	async function submit() {
		if (!name) return;
		saving = true;
		failure = '';
		try {
			await renameIdentity({ from: name, to: renameTo });
			onClose();
			await onRenamed();
		} catch (cause) {
			failure = errorMessage(cause, 'Could not rename the identity. Try again.');
		} finally {
			saving = false;
		}
	}
</script>

<datalist id="identity-names">
	{#each otherNames as item (item)}
		<option value={item}></option>
	{/each}
</datalist>

<Dialog.Root
	open={name !== null}
	onOpenChange={(open) => {
		if (!open) onClose();
	}}
>
	<Dialog.Content class="sm:max-w-md">
		{#if name}
			<Dialog.Header>
				<Dialog.Title>Rename {name}</Dialog.Title>
				<Dialog.Description>
					{#if mergeTarget}
						Both become one identity with all their pictures. Recordings made before keep the old
						name.
					{:else}
						Recordings made before keep the old name.
					{/if}
				</Dialog.Description>
			</Dialog.Header>
			<form
				class="flex flex-col gap-3"
				onsubmit={(event) => {
					event.preventDefault();
					void submit();
				}}
			>
				<label for="rename-identity" class="text-sm font-medium">Name or number</label>
				<div class="flex flex-wrap gap-2">
					<Input
						id="rename-identity"
						bind:value={renameTo}
						list="identity-names"
						maxlength={40}
						autocomplete="off"
						required
						class="max-w-48"
					/>
					<Button type="submit" disabled={saving}>
						{#if saving}
							Saving…
						{:else if mergeTarget}
							Merge with {mergeTarget}
						{:else}
							Rename
						{/if}
					</Button>
				</div>
				{#if failure}
					<p role="alert" class="text-sm text-danger-foreground">{failure}</p>
				{/if}
			</form>
		{/if}
	</Dialog.Content>
</Dialog.Root>
