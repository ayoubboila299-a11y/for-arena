-- Choose outfit 1 (black) or 2 (navy), then restart the resource.
local outfit = 1
local modelID = 171
local txd
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(txd) then destroyElement(txd) end
    txd = nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    if outfit ~= 1 and outfit ~= 2 then
        outputDebugString("suit_171: choose outfit 1 or 2", 1)
        return
    end
    txd = engineLoadTXD(string.format("variants/%02d.txd", outfit))
    if not txd then outputDebugString("suit_171: TXD load failed", 1); return end
    if not engineImportTXD(txd, modelID) then
        outputDebugString("suit_171: TXD import failed", 1)
        cleanup()
        return
    end
    imported = true
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
