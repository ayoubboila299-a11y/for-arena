-- Client-side replacement of the original GTA SA police texture for skin 280.
-- Stop any other resource replacing skin 280 before testing this resource.
local commanderTXD

addEventHandler("onClientResourceStart", resourceRoot, function()
    commanderTXD = engineLoadTXD("lapd1_WT_Commander.txd")
    if not commanderTXD then
        outputDebugString("WT commander: failed to load TXD", 1)
        return
    end
    if not engineImportTXD(commanderTXD, 280) then
        outputDebugString("WT commander: failed to import texture for ID 280", 1)
    end
end)

addEventHandler("onClientResourceStop", resourceRoot, function()
    if commanderTXD then
        engineRestoreModel(280)
    end
end)
