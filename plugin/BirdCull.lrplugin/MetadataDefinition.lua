return {
    title = 'BirdCull 鸟类筛片',
    id = 'com.birdcull.lightroom.metadata',

    metadataFieldsForPhotos = {
        { id = 'bc_score',     title = 'BirdCull 综合评分', dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_sharpness', title = 'BirdCull 头部锐度', dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_species',   title = 'BirdCull 鸟种',     dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_angle',     title = 'BirdCull 头部朝向', dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_pose',      title = 'BirdCull 鸟类姿态', dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_burst',     title = 'BirdCull 连拍分组', dataType = 'string', searchable = true, browsable = true },
        { id = 'bc_summary',   title = 'BirdCull AI 评语',  dataType = 'string', searchable = true, browsable = false },
    },

    schemaVersion = 2,
}
