return {
    LrSdkVersion = 12.0,
    LrSdkMinimumVersion = 8.0,

    LrToolkitIdentifier = 'com.birdcull.lightroom.plugin',
    LrPluginName = 'BirdCull 鸟类智能筛片',

    LrPluginInfoProvider = 'PluginInfoProvider.lua',
    LrMetadataProvider = 'MetadataDefinition.lua',
    LrMetadataTagsetFactory = 'Tagset.lua',

    LrLibraryMenuItems = {
        {
            title = '鸟类智能筛片 (BirdCull)...',
            file = 'CullSelected.lua',
            enabledWhen = 'photosSelected',
        },
    },

    LrExportMenuItems = {
        {
            title = '鸟类智能筛片 (BirdCull)...',
            file = 'CullSelected.lua',
            enabledWhen = 'photosSelected',
        },
    },

    VERSION = { major = 0, minor = 5, revision = 0, build = 3 },
}
