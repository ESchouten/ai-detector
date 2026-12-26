<script lang="ts">
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { canonicalName, type NamedIndividual } from '#lib/individuals.ts';

	let {
		identity = $bindable(),
		names,
		saving,
		onRename
	}: {
		/** Who to rename; the dialog is open while there is one. */
		identity: NamedIndividual | undefined;
		names: string[];
		saving: boolean;
		onRename: (identity: NamedIndividual, name: string) => Promise<void>;
	} = $props();

	let name = $derived(identity?.name ?? '');
	const others = $derived(names.filter((other) => other !== identity?.name));
	/** The one it becomes one with, when its new name is somebody's already. */
	const merged = $derived(others.find((other) => other === canonicalName(name.trim(), others)));
</script>

<datalist id="identity-names">
	{#each others as other (other)}
		<option value={other}></option>
	{/each}
</datalist>

<Dialog.Root
	open={!!identity}
	onOpenChange={(open) => {
		if (!open) identity = undefined;
	}}
>
	<Dialog.Content class="sm:max-w-md">
		{#if identity}
			<Dialog.Header>
				<Dialog.Title>Rename {identity.name}</Dialog.Title>
				<Dialog.Description>
					{#if merged}
						Both become one identity with all their pictures. Recordings made before keep the old
						name.
					{:else}
						Recordings made before keep the old name.
					{/if}
				</Dialog.Description>
			</Dialog.Header>
			<form
				class="flex flex-col gap-3"
				onsubmit={async (event) => {
					event.preventDefault();
					if (identity) await onRename(identity, name);
					identity = undefined;
				}}
			>
				<label for="rename-identity" class="text-sm font-medium">Name or number</label>
				<div class="flex flex-wrap gap-2">
					<Input
						id="rename-identity"
						bind:value={name}
						list="identity-names"
						maxlength={40}
						autocomplete="off"
						required
						class="max-w-48"
					/>
					<Button type="submit" disabled={saving || !name.trim()}>
						{#if saving}
							Saving…
						{:else if merged}
							Merge with {merged}
						{:else}
							Rename
						{/if}
					</Button>
				</div>
			</form>
		{/if}
	</Dialog.Content>
</Dialog.Root>
